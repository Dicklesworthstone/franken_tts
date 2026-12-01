import Foundation

enum LiveSpeechPlaybackError: LocalizedError, Equatable {
    case invalidConfiguration
    case invalidSamples
    case inputClosed
    case stalled
    case outputUnavailable
    case interrupted

    var errorDescription: String? {
        switch self {
        case .invalidConfiguration:
            "The live audio buffer configuration is invalid."
        case .invalidSamples:
            "The live audio packet is invalid."
        case .inputClosed:
            "The live audio stream has already finished."
        case .stalled:
            "Audio playback stopped making progress. Check the audio output and try again."
        case .outputUnavailable:
            "The audio output could not prepare a playback buffer."
        case .interrupted:
            "Live playback was interrupted by an audio output change. Try again when the output is ready."
        }
    }
}

/// Capacity covers buffers waiting to be scheduled and those still playing on the device.
/// This transport state is independent of AVFoundation so cancellation, backpressure, and
/// drain ordering can be exercised without an audio device.
final class LivePlaybackGate: @unchecked Sendable {
    struct Reservation: Hashable, Sendable {
        fileprivate let id: UInt64
    }

    let maximumSamples: Int
    let stallTimeout: TimeInterval
    private let condition = NSCondition()
    private var reservations: [Reservation: Int] = [:]
    private var nextID: UInt64 = 0
    private var bufferedSamples = 0
    private var peakSamples = 0
    private var sealed = false
    private var result: Result<Void, Error>?
    private var completions: [@Sendable (Result<Void, Error>) -> Void] = []

    init(maximumSamples: Int = 48_000, stallTimeout: TimeInterval = 30) throws {
        guard maximumSamples > 0, stallTimeout.isFinite, stallTimeout > 0 else {
            throw LiveSpeechPlaybackError.invalidConfiguration
        }
        self.maximumSamples = maximumSamples
        self.stallTimeout = stallTimeout
    }

    /// Blocks the producer, never the main actor or the audio completion callback.
    /// A terminal failure broadcasts before invoking any completion so Cancel can
    /// always release a producer blocked by a stopped or interrupted audio device.
    func reserve(_ count: Int) throws -> Reservation {
        guard count > 0, count <= maximumSamples else {
            throw LiveSpeechPlaybackError.invalidSamples
        }
        let deadline = ProcessInfo.processInfo.systemUptime + stallTimeout
        condition.lock()
        while result == nil, !sealed, bufferedSamples > maximumSamples - count {
            let remaining = deadline - ProcessInfo.processInfo.systemUptime
            guard remaining > 0 else {
                condition.unlock()
                fail(LiveSpeechPlaybackError.stalled)
                throw LiveSpeechPlaybackError.stalled
            }
            _ = condition.wait(until: Date(timeIntervalSinceNow: min(remaining, 0.25)))
        }
        if case .failure(let error)? = result {
            condition.unlock()
            throw error
        }
        guard !sealed, result == nil else {
            condition.unlock()
            throw LiveSpeechPlaybackError.inputClosed
        }
        nextID &+= 1
        let reservation = Reservation(id: nextID)
        reservations[reservation] = count
        bufferedSamples += count
        peakSamples = max(peakSamples, bufferedSamples)
        condition.unlock()
        return reservation
    }

    func canPlay(_ reservation: Reservation) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        return result == nil && reservations[reservation] != nil
    }

    func completed(_ reservation: Reservation) {
        var callbacks: [@Sendable (Result<Void, Error>) -> Void] = []
        condition.lock()
        guard result == nil, let count = reservations.removeValue(forKey: reservation) else {
            condition.unlock()
            return
        }
        bufferedSamples -= count
        if sealed, reservations.isEmpty {
            result = .success(())
            callbacks = completions
            completions.removeAll()
        }
        condition.broadcast()
        condition.unlock()
        for callback in callbacks { callback(.success(())) }
    }

    /// Seals input and completes only after every accepted buffer was played.
    func finish(_ completion: @escaping @Sendable (Result<Void, Error>) -> Void) {
        condition.lock()
        sealed = true
        if result == nil, reservations.isEmpty { result = .success(()) }
        let resolved = result
        if resolved == nil { completions.append(completion) }
        condition.broadcast()
        condition.unlock()
        if let resolved { completion(resolved) }
    }

    /// The continuation and timeout are independent of any audio/control queue.
    /// A device call that stalls cannot prevent a cancelled drain from returning.
    func waitUntilFinished() async throws {
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                finish { continuation.resume(with: $0) }
                DispatchQueue.global(qos: .utility).asyncAfter(
                    deadline: .now() + stallTimeout
                ) { [weak self] in
                    self?.fail(LiveSpeechPlaybackError.stalled)
                }
            }
            try Task.checkCancellation()
        } onCancel: {
            self.fail(CancellationError())
        }
    }

    @discardableResult
    func fail(_ error: Error) -> Bool {
        condition.lock()
        guard result == nil else {
            condition.unlock()
            return false
        }
        let failure: Result<Void, Error> = .failure(error)
        result = failure
        sealed = true
        reservations.removeAll()
        bufferedSamples = 0
        let callbacks = completions
        completions.removeAll()
        condition.broadcast()
        condition.unlock()
        for callback in callbacks { callback(failure) }
        return true
    }

    var queuedSamples: Int {
        condition.lock()
        defer { condition.unlock() }
        return bufferedSamples
    }

    var peakQueuedSamples: Int {
        condition.lock()
        defer { condition.unlock() }
        return peakSamples
    }
}

#if canImport(AVFoundation)
import AVFoundation

/// One live utterance, including its text-chunk pauses, at native mono 24 kHz.
/// The sink owns every scheduled PCM buffer until the device finishes playing it.
/// It never dispatches one unbounded main-actor task per packet.
final class LiveSpeechPlayer: @unchecked Sendable {
    private let gate: LivePlaybackGate
    private let control = DispatchQueue(label: "franken_tts.live-audio", qos: .userInitiated)
    private let producer = NSLock()
    private let audioEngine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private var observers: [NSObjectProtocol] = []

    init() throws {
        gate = try LivePlaybackGate()
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: 24_000, channels: 1, interleaved: false
        ) else {
            throw LiveSpeechPlaybackError.outputUnavailable
        }
        self.format = format
        try control.sync {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback)
            try session.setActive(true)
            audioEngine.attach(player)
            audioEngine.connect(player, to: audioEngine.mainMixerNode, format: format)
            audioEngine.prepare()
            try audioEngine.start()
        }
        observers.append(NotificationCenter.default.addObserver(
            forName: AVAudioSession.interruptionNotification, object: nil, queue: nil
        ) { [weak self] notification in
            let raw = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            if raw == AVAudioSession.InterruptionType.began.rawValue {
                self?.fail(LiveSpeechPlaybackError.interrupted)
            }
        })
        observers.append(NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: audioEngine, queue: nil
        ) { [weak self] _ in
            self?.fail(LiveSpeechPlaybackError.interrupted)
        })
    }

    /// Call on a producer thread, not the main actor: the two-second audio budget
    /// deliberately applies backpressure when generation outruns the device.
    /// Large pauses/packets are split before allocation, and samples stay unchanged.
    func enqueue(_ samples: [Float]) throws {
        guard !samples.isEmpty else { return }
        guard samples.allSatisfy(\.isFinite) else {
            fail(LiveSpeechPlaybackError.invalidSamples)
            throw LiveSpeechPlaybackError.invalidSamples
        }
        producer.lock()
        defer { producer.unlock() }
        var offset = 0
        while offset < samples.count {
            let count = min(samples.count - offset, min(gate.maximumSamples, 7_680))
            let reservation = try gate.reserve(count)
            guard let buffer = AVAudioPCMBuffer(
                pcmFormat: format, frameCapacity: AVAudioFrameCount(count)
            ), let destination = buffer.floatChannelData?[0] else {
                fail(LiveSpeechPlaybackError.outputUnavailable)
                throw LiveSpeechPlaybackError.outputUnavailable
            }
            buffer.frameLength = AVAudioFrameCount(count)
            samples.withUnsafeBufferPointer { source in
                destination.update(from: source.baseAddress! + offset, count: count)
            }
            control.async { [self] in
                guard gate.canPlay(reservation) else { return }
                player.scheduleBuffer(
                    buffer, at: nil, options: [], completionCallbackType: .dataPlayedBack
                ) { [gate, buffer] _ in
                    withExtendedLifetime(buffer) { gate.completed(reservation) }
                }
                if !player.isPlaying { player.play() }
            }
            offset += count
        }
    }

    /// Suspends until the output device has played every accepted sample, including
    /// downstream output latency. Cancellation releases this wait immediately.
    func finish() async throws {
        defer {
            // Device playback already completed on success. Teardown must never
            // delay the caller's cancellation or run on a rendering callback.
            control.async { [audioEngine, player] in
                player.stop()
                audioEngine.stop()
            }
        }
        try await gate.waitUntilFinished()
    }

    /// Safe from any thread, even while enqueue is blocked waiting for capacity.
    func cancel() {
        fail(CancellationError())
    }

    private func fail(_ error: Error) {
        guard gate.fail(error) else { return }
        control.async { [audioEngine, player] in
            player.stop()
            audioEngine.stop()
        }
    }

    deinit {
        gate.fail(CancellationError())
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
        control.async { [audioEngine, player] in
            player.stop()
            audioEngine.stop()
        }
    }
}
#endif
