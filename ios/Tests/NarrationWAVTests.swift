import Foundation
import XCTest
@testable import FrankenTTS

final class NarrationWAVTests: XCTestCase {
    private func scratch() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: dir) }
        return dir
    }

    func testCompleteDocumentMatchesSingleWAVIncludingSilenceBetweenPassages() async throws {
        let writer = try NarrationWAV(directory: scratch())
        try await writer.append([-1, 0.5], precedingSilence: 0)
        try await writer.append([1], precedingSilence: 2)
        let clip = try await writer.finish()
        XCTAssertEqual(clip.passages, 2)
        XCTAssertEqual(clip.sampleCount, 5)
        XCTAssertEqual(try Data(contentsOf: clip.url), WavWriter.data(from: [-1, 0.5, 0, 0, 1]))
        do {
            try await writer.append([0], precedingSilence: 0)
            XCTFail("finalized writer accepted another passage")
        } catch NarrationFileError.finished {}
    }

    func testInterruptedWriteDropsUncommittedSilenceAndPartialPassage() async throws {
        let writer = try NarrationWAV(directory: scratch())
        try await writer.append([0.25, -0.5], precedingSilence: 0)
        // The third poll occurs after both the separator and a block of speech were written.
        let counter = CancellationProbe(cancelOn: 3)
        do {
            try await writer.append(
                Array(repeating: 0.8, count: WavWriter.blockSamples + 1),
                precedingSilence: 4, checkCancellation: counter.check)
            XCTFail("interrupted append unexpectedly finished")
        } catch is CancellationError {}
        let clip = try await writer.finish()
        XCTAssertEqual(clip.passages, 1)
        XCTAssertEqual(clip.sampleCount, 2)
        XCTAssertEqual(try Data(contentsOf: clip.url), WavWriter.data(from: [0.25, -0.5]))
    }

    func testFileBackedSpectrumAndWaveformMatchDecodedSamples() async throws {
        let writer = try NarrationWAV(directory: scratch())
        let samples = (0..<1024).map { Float(sin(Double($0) * 0.1)) }
        try await writer.append(samples, precedingSilence: 0)
        let clip = try await writer.finish()
        let fromDisk = SignalAnalysis(narrationWAV: clip.url)
        let expected = SignalAnalysis(samples: samples.map { Float(WavWriter.pcm16($0)) / 32767 })
        XCTAssertEqual(fromDisk.waveHighs, expected.waveHighs)
        XCTAssertEqual(fromDisk.waveLows, expected.waveLows)
        XCTAssertEqual(fromDisk.magnitudes, expected.magnitudes)
    }

    func testRetryCopiesPrefixWithoutRewritingOrReplayingIt() async throws {
        let directory = try scratch()
        let original = try NarrationWAV(directory: directory)
        try await original.append([0.2, -1], precedingSilence: 0)
        let prefix = try await original.finish()
        let originalBytes = try Data(contentsOf: prefix.url)

        let second = try NarrationWAV(directory: directory)
        try await second.restorePrefix(prefix)
        let advanced = await second.hasNewPassages(after: prefix.passages)
        XCTAssertFalse(advanced)
        try await second.append([0.7], precedingSilence: 2)
        let extended = try await second.finish()
        XCTAssertNotEqual(extended.url, prefix.url)
        XCTAssertEqual(extended.passages, 2)

        // A second interruption may resume from the replacement prefix.
        let third = try NarrationWAV(directory: directory)
        try await third.restorePrefix(extended)
        try await third.append([0.1], precedingSilence: 1)
        let complete = try await third.finish()
        XCTAssertEqual(complete.passages, 3)
        XCTAssertEqual(try Data(contentsOf: complete.url), WavWriter.data(from: [0.2, -1, 0, 0, 0.7, 0, 0.1]))
        XCTAssertEqual(try Data(contentsOf: prefix.url), originalBytes)
        XCTAssertEqual(try Data(contentsOf: extended.url), WavWriter.data(from: [0.2, -1, 0, 0, 0.7]))
    }

    func testInterruptedCopyAndStalePrefixNeverCommitAnyPassages() async throws {
        let directory = try scratch()
        let original = try NarrationWAV(directory: directory)
        let samples = [Float](repeating: 0.3, count: WavWriter.blockSamples * 2)
        try await original.append(samples, precedingSilence: 0)
        let prefix = try await original.finish()
        let retry = try NarrationWAV(directory: directory)
        do {
            try await retry.restorePrefix(prefix, checkCancellation: CancellationProbe(cancelOn: 3).check)
            XCTFail("partially copied prefix was accepted")
        } catch is CancellationError {}
        let advanced = await retry.hasNewPassages(after: 0)
        XCTAssertFalse(advanced)
        XCTAssertEqual(try Data(contentsOf: prefix.url), WavWriter.data(from: samples))

        let mismatched = NarrationClip(url: prefix.url, sampleCount: prefix.sampleCount - 1, passages: 1)
        do {
            try await retry.restorePrefix(mismatched)
            XCTFail("mis-sized prefix was accepted")
        } catch NarrationFileError.invalidPrefix {}
        try await retry.restorePrefix(prefix)
        let recovered = try await retry.finish()
        XCTAssertEqual(try Data(contentsOf: recovered.url), try Data(contentsOf: prefix.url))
    }

    func testRetryKeepsOriginalVoiceAcrossRenameAndRefusesReplacementOrRemoval() {
        var saved = EnrolledVoice(
            id: UUID(), name: "Original", vector: [0.25],
            pack: SavedVoicePack(usesReference: true, generation: UUID()))
        let request = NarrationRequest(
            text: "First. Second.", language: .english, seed: 7, listenLive: false,
            speaker: saved.vector, voicePack: nil, voiceLabel: saved.name, enrolled: saved)
        saved.name = "Renamed"
        XCTAssertTrue(request.canReuseVoice(saved))
        XCTAssertEqual(request.voiceLabel, "Original")
        XCTAssertFalse(request.canReuseVoice(nil))
        saved.pack = SavedVoicePack(usesReference: true, generation: UUID())
        XCTAssertFalse(request.canReuseVoice(saved))
        saved.pack = request.enrolled?.pack
        saved.vector = [-0.1]
        XCTAssertFalse(request.canReuseVoice(saved))
    }

    func testCancelledTaskCanRecoverFinalizedAudio() async throws {
        let writer = try NarrationWAV(directory: scratch())
        try await writer.append([1], precedingSilence: 0)
        let clip = try await Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await writer.finish()
        }.value
        XCTAssertEqual(try Data(contentsOf: clip.url), WavWriter.data(from: [1]))
    }

    func testRefusalsLeaveCommittedPassagesIntact() async throws {
        let writer = try NarrationWAV(directory: scratch())
        do {
            _ = try await writer.finish()
            XCTFail("empty narration produced a file")
        } catch NarrationFileError.noAudio {}
        try await writer.append([0], precedingSilence: 0)
        do {
            try await writer.append([0], precedingSilence: Int.max)
            XCTFail("accepted a RIFF length overflow")
        } catch NarrationFileError.tooLarge {}
        do {
            try await writer.append([], precedingSilence: 2)
            XCTFail("accepted a silent separator as a passage")
        } catch NarrationFileError.noAudio {}
        let clip = try await writer.finish()
        XCTAssertEqual(clip.passages, 1)
        XCTAssertEqual(try Data(contentsOf: clip.url), WavWriter.data(from: [0]))
    }
}

private final class CancellationProbe: @unchecked Sendable {
    let lock = NSLock()
    var remaining: Int

    init(cancelOn: Int) { remaining = cancelOn }

    func check() throws {
        lock.lock()
        defer { lock.unlock() }
        remaining -= 1
        if remaining == 0 { throw CancellationError() }
    }
}
