import Foundation

/// Mono 16-bit 24 kHz RIFF/WAV, the CLI's own output layout, for sharing.
enum WavWriter {
    static let sampleRate = 24_000
    static let blockSamples = 32_768

    static func header(sampleCount: Int) -> Data {
        var data = Data(capacity: 44)
        func chunk(_ tag: String) { data.append(contentsOf: Array(tag.utf8)) }
        func u32(_ value: UInt32) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        func u16(_ value: UInt16) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        chunk("RIFF")
        u32(UInt32(36 + sampleCount * 2))
        chunk("WAVE")
        chunk("fmt ")
        u32(16)
        u16(1) // PCM
        u16(1) // mono
        u32(UInt32(sampleRate))
        u32(UInt32(sampleRate * 2)) // byte rate
        u16(2) // block align
        u16(16) // bits
        chunk("data")
        u32(UInt32(sampleCount * 2))
        return data
    }

    static func pcm16(_ sample: Float) -> Int16 {
        // A non-finite value would otherwise become a full-scale click.
        let finite = sample.isFinite ? sample : 0
        return Int16((max(-1, min(1, finite)) * 32767).rounded()).littleEndian
    }

    static func data(from samples: [Float]) -> Data {
        var data = header(sampleCount: samples.count)
        data.reserveCapacity(44 + samples.count * 2)
        for sample in samples {
            withUnsafeBytes(of: pcm16(sample)) { data.append(contentsOf: $0) }
        }
        return data
    }

    /// The app already retains the mastered float samples for the waveform and video.
    /// Encode the playback file in blocks so a long result needs only bounded scratch.
    static func write(_ samples: [Float], to url: URL) throws {
        guard samples.count <= (Int(UInt32.max) - 36) / 2 else {
            throw NarrationFileError.tooLarge
        }
        try Task.checkCancellation()
        try header(sampleCount: samples.count).write(to: url, options: .withoutOverwriting)
        var completed = false
        defer {
            if !completed { try? FileManager.default.removeItem(at: url) }
        }
        let handle = try FileHandle(forWritingTo: url)
        do {
            try handle.seekToEnd()
            for start in stride(from: 0, to: samples.count, by: blockSamples) {
                try Task.checkCancellation()
                let end = min(start + blockSamples, samples.count)
                let block = samples[start..<end].map(pcm16)
                try block.withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
            }
            try handle.close()
        } catch {
            try? handle.close()
            throw error
        }
        completed = true
    }
}

enum NarrationFileError: LocalizedError {
    case tooLarge, noAudio, finished, invalidPrefix

    var errorDescription: String? {
        switch self {
        case .tooLarge: "Audio exceeds the WAV format's size limit."
        case .noAudio: "The passage did not produce audio."
        case .finished: "The narration recording is already finalized."
        case .invalidPrefix: "The saved narration prefix is missing or damaged."
        }
    }
}

struct NarrationClip: Sendable {
    let url: URL
    let sampleCount: Int
    let passages: Int
}

/// One writer per narration. The committed boundary moves only after the entire
/// passage and its preceding silence reach the file. Finalization deliberately
/// works in a cancelled task and drops any interrupted append beyond that boundary.
actor NarrationWAV {
    private let url: URL
    private var handle: FileHandle?
    private var published = false
    private var samples = 0
    private var passages = 0

    init(directory: URL = FileManager.default.temporaryDirectory) throws {
        let destination = directory.appendingPathComponent("franken_tts-\(UUID().uuidString).wav")
        try WavWriter.header(sampleCount: 0).write(to: destination, options: .withoutOverwriting)
        do {
            handle = try FileHandle(forWritingTo: destination)
        } catch {
            try? FileManager.default.removeItem(at: destination)
            throw error
        }
        url = destination
    }

    deinit {
        try? handle?.close()
        if !published { try? FileManager.default.removeItem(at: url) }
    }

    /// Start a new recording from a finalized prefix. The original remains
    /// immutable for playback, sharing, and another retry if this copy fails.
    func restorePrefix(
        _ clip: NarrationClip,
        checkCancellation: @Sendable () throws -> Void = { try Task.checkCancellation() }
    ) throws {
        guard let handle, samples == 0, passages == 0, clip.url != url,
              clip.passages > 0, clip.sampleCount > 0,
              clip.sampleCount <= (Int(UInt32.max) - 36) / 2 else {
            throw NarrationFileError.invalidPrefix
        }
        try checkCancellation()
        let source = try FileHandle(forReadingFrom: clip.url)
        defer { try? source.close() }
        let payloadBytes = clip.sampleCount * 2
        guard try source.seekToEnd() == UInt64(44 + payloadBytes) else {
            throw NarrationFileError.invalidPrefix
        }
        try source.seek(toOffset: 0)
        guard try source.read(upToCount: 44) == WavWriter.header(sampleCount: clip.sampleCount) else {
            throw NarrationFileError.invalidPrefix
        }
        try handle.seek(toOffset: 44)
        var remaining = payloadBytes
        while remaining > 0 {
            try checkCancellation()
            guard let block = try source.read(upToCount: min(remaining, WavWriter.blockSamples * 2)),
                  !block.isEmpty else { throw NarrationFileError.invalidPrefix }
            try handle.write(contentsOf: block)
            remaining -= block.count
        }
        try checkCancellation()
        samples = clip.sampleCount
        passages = clip.passages
    }

    func append(
        _ pcm: [Float], precedingSilence: Int,
        checkCancellation: @Sendable () throws -> Void = { try Task.checkCancellation() }
    ) throws {
        guard let handle else { throw NarrationFileError.finished }
        guard !pcm.isEmpty else { throw NarrationFileError.noAudio }
        let remaining = (Int(UInt32.max) - 36) / 2 - samples
        guard precedingSilence >= 0, precedingSilence <= remaining,
              pcm.count <= remaining - precedingSilence else { throw NarrationFileError.tooLarge }
        try handle.seek(toOffset: UInt64(44 + 2 * samples))
        var silenceLeft = precedingSilence
        while silenceLeft > 0 {
            try checkCancellation()
            let block = min(silenceLeft, WavWriter.blockSamples)
            try handle.write(contentsOf: Data(count: block * 2))
            silenceLeft -= block
        }
        for start in stride(from: 0, to: pcm.count, by: WavWriter.blockSamples) {
            try checkCancellation()
            let end = min(start + WavWriter.blockSamples, pcm.count)
            let block = pcm[start..<end].map(WavWriter.pcm16)
            try block.withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
        }
        try checkCancellation()
        samples += precedingSilence + pcm.count
        passages += 1
    }

    func finish() throws -> NarrationClip {
        guard let handle else { throw NarrationFileError.finished }
        guard passages > 0 else { throw NarrationFileError.noAudio }
        try handle.truncate(atOffset: UInt64(44 + samples * 2))
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: WavWriter.header(sampleCount: samples))
        try handle.close()
        self.handle = nil
        published = true
        return NarrationClip(url: url, sampleCount: samples, passages: passages)
    }

    func hasNewPassages(after count: Int) -> Bool { passages > count && !published }
}
