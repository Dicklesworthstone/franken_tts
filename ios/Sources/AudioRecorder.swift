// Enrollment capture: microphone → mono Float32 at 24 kHz, the exact PCM the speaker
// encoder consumes. The recording lives only in memory and is handed to the engine,
// matching the app's microphone permission copy.
//
// Threading: the AVAudioEngine tap fires on a realtime audio thread, which must never
// block on the main thread. Conversion and accumulation therefore happen inside a small
// lock-protected sink the tap owns; the UI observes only the main-actor fields.

import AVFoundation
import Foundation

/// Owned by the audio tap: converts to 24 kHz mono and accumulates under a lock.
private final class CaptureSink: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []
    private var recentPeak: Float = 0
    private let maximumSamples: Int
    let converter: AVAudioConverter
    let format: AVAudioFormat

    init?(from input: AVAudioFormat, maximumSamples: Int) {
        guard maximumSamples > 0 else { return nil }
        self.maximumSamples = maximumSamples
        guard
            let target = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: AudioRecorder.targetRate,
                channels: 1, interleaved: false),
            let converter = AVAudioConverter(from: input, to: target)
        else { return nil }
        self.converter = converter
        self.format = target
    }

    func consume(_ buffer: AVAudioPCMBuffer) {
        let ratio = format.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
            return
        }
        var served = false
        _ = converter.convert(to: out, error: nil) { _, status in
            if served {
                status.pointee = .noDataNow
                return nil
            }
            served = true
            status.pointee = .haveData
            return buffer
        }
        guard let channel = out.floatChannelData?[0], out.frameLength > 0 else { return }
        let chunk = UnsafeBufferPointer(start: channel, count: Int(out.frameLength))
        var peak: Float = 0
        for value in chunk { peak = max(peak, abs(value)) }
        lock.lock()
        samples.append(contentsOf: chunk.prefix(maximumSamples - samples.count))
        recentPeak = peak
        lock.unlock()
    }

    /// Most recent chunk's peak, for the live level meter.
    func levelPeek() -> Float {
        lock.lock()
        defer { lock.unlock() }
        return recentPeak
    }

    func drain() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        let out = samples
        samples = []
        return out
    }
}

@MainActor
@Observable
final class AudioRecorder {
    nonisolated static let targetRate: Double = 24_000

    var isRecording = false
    var seconds: Double = 0
    /// 0...1 input level for the meter, updated a few times a second.
    var level: Float = 0

    private let audioEngine = AVAudioEngine()
    private var sink: CaptureSink?
    private var timer: Timer?
    private var recordingStartedUptime: TimeInterval?

    func start(maximumSeconds: Int = 60) throws {
        guard !isRecording else {
            throw EngineError.native("voice capture is already running")
        }
        let session = AVAudioSession.sharedInstance()
        // .default keeps the system input chain, including automatic gain control.
        // .measurement disables it and hands over raw low-gain samples: on a phone held
        // at arm's length that is whisper-level PCM, the speaker encoder embeds the
        // whisper, and everything synthesized with that vector is near-silent. Found
        // the hard way on a real device.
        try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
        try session.setActive(true)

        let input = audioEngine.inputNode
        let inputFormat = input.outputFormat(forBus: 0)
        guard (1...60).contains(maximumSeconds),
              let sink = CaptureSink(from: inputFormat, maximumSamples: maximumSeconds * Int(Self.targetRate)) else {
            try? session.setCategory(.playback)
            throw EngineError.native("cannot build the 24 kHz capture pipeline")
        }
        self.sink = sink
        input.installTap(onBus: 0, bufferSize: 4096, format: inputFormat) { buffer, _ in
            sink.consume(buffer)
        }
        audioEngine.prepare()
        do {
            try audioEngine.start()
        } catch {
            // `installTap` succeeds before the engine starts. Leaving it installed on
            // this error path makes the next retry raise an Objective-C exception for
            // installing a second tap on the same bus.
            input.removeTap(onBus: 0)
            self.sink = nil
            try? session.setCategory(.playback)
            throw error
        }
        isRecording = true
        seconds = 0
        recordingStartedUptime = ProcessInfo.processInfo.systemUptime
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                if let started = self.recordingStartedUptime {
                    self.seconds = max(0, ProcessInfo.processInfo.systemUptime - started)
                }
                self.level = min(1, (self.sink?.levelPeek() ?? 0) * 1.6)
            }
        }
    }

    /// Stops and returns the captured 24 kHz mono PCM.
    func stop() -> [Float] {
        guard isRecording else { return [] }
        timer?.invalidate()
        timer = nil
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        isRecording = false
        recordingStartedUptime = nil
        try? AVAudioSession.sharedInstance().setCategory(.playback)
        let samples = sink?.drain() ?? []
        sink = nil
        level = 0
        return samples
    }
}
