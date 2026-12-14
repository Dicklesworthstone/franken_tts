// The Rust engine behind an actor: one handle, strictly serialized access, exactly the
// concurrency contract crates/ftts-ffi documents.

import FttsCore
import Foundation

struct Preset: Identifiable, Decodable {
    let name: String
    let character: String
    var id: String { name }
}

/// Target-language conditioning, independent of the selected voice's reference language.
/// Raw values are the canonical names accepted by the native engine.
enum SynthesisLanguage: String, CaseIterable, Identifiable, Sendable {
    case english
    case auto
    case chinese
    case german
    case italian
    case portuguese
    case spanish
    case japanese
    case korean
    case french
    case russian

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .auto: "Automatic"
        case .chinese: "Chinese"
        case .english: "English"
        case .german: "German"
        case .italian: "Italian"
        case .portuguese: "Portuguese"
        case .spanish: "Spanish"
        case .japanese: "Japanese"
        case .korean: "Korean"
        case .french: "French"
        case .russian: "Russian"
        }
    }
}

struct SynthesisProfile: Decodable, Sendable {
    let totalMs: Double
    let generationMs: Double
    let prefillMs: Double
    let microdecoderMs: Double
    let feedbackMs: Double
    let talkerMs: Double
    let codecActiveMs: Double
    let codecBackpressureMs: Double
    let codecTailMs: Double
    let codecUserInitiatedQos: Bool
    let frames: UInt64
    let teamPartitions: Int

    enum CodingKeys: String, CodingKey {
        case totalMs = "total_ms"
        case generationMs = "generation_ms"
        case prefillMs = "prefill_ms"
        case microdecoderMs = "microdecoder_ms"
        case feedbackMs = "feedback_ms"
        case talkerMs = "talker_ms"
        case codecActiveMs = "codec_active_ms"
        case codecBackpressureMs = "codec_backpressure_ms"
        case codecTailMs = "codec_tail_ms"
        case codecUserInitiatedQos = "codec_user_initiated_qos"
        case frames
        case teamPartitions = "team_partitions"
    }

    /// Keep profile decoding compatible with older xcframework slices.
    ///
    /// The app's device, simulator, and Mac Catalyst slices can be rebuilt at different times
    /// during development. The original timing fields remain required because their absence means
    /// the payload is not a synthesis profile; newly added diagnostic fields fail closed to their
    /// neutral values so one older native slice cannot discard the entire otherwise-valid profile.
    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        totalMs = try values.decode(Double.self, forKey: .totalMs)
        generationMs = try values.decode(Double.self, forKey: .generationMs)
        prefillMs = try values.decode(Double.self, forKey: .prefillMs)
        microdecoderMs = try values.decode(Double.self, forKey: .microdecoderMs)
        feedbackMs = try values.decode(Double.self, forKey: .feedbackMs)
        talkerMs = try values.decode(Double.self, forKey: .talkerMs)
        codecActiveMs = try values.decode(Double.self, forKey: .codecActiveMs)
        codecBackpressureMs = try values.decodeIfPresent(
            Double.self, forKey: .codecBackpressureMs) ?? 0
        codecTailMs = try values.decodeIfPresent(Double.self, forKey: .codecTailMs) ?? 0
        codecUserInitiatedQos = try values.decodeIfPresent(
            Bool.self, forKey: .codecUserInitiatedQos) ?? false
        frames = try values.decode(UInt64.self, forKey: .frames)
        teamPartitions = try values.decode(Int.self, forKey: .teamPartitions)
    }

    init(
        totalMs: Double,
        generationMs: Double,
        prefillMs: Double,
        microdecoderMs: Double,
        feedbackMs: Double,
        talkerMs: Double,
        codecActiveMs: Double,
        codecBackpressureMs: Double,
        codecTailMs: Double,
        codecUserInitiatedQos: Bool,
        frames: UInt64,
        teamPartitions: Int
    ) {
        self.totalMs = totalMs
        self.generationMs = generationMs
        self.prefillMs = prefillMs
        self.microdecoderMs = microdecoderMs
        self.feedbackMs = feedbackMs
        self.talkerMs = talkerMs
        self.codecActiveMs = codecActiveMs
        self.codecBackpressureMs = codecBackpressureMs
        self.codecTailMs = codecTailMs
        self.codecUserInitiatedQos = codecUserInitiatedQos
        self.frames = frames
        self.teamPartitions = teamPartitions
    }

    var otherGenerationMs: Double {
        max(0, generationMs - prefillMs - microdecoderMs - feedbackMs - talkerMs)
    }

    var generatorGlueMs: Double {
        max(0, otherGenerationMs - codecBackpressureMs)
    }

    func adding(_ other: SynthesisProfile) -> SynthesisProfile {
        SynthesisProfile(
            totalMs: totalMs + other.totalMs,
            generationMs: generationMs + other.generationMs,
            prefillMs: prefillMs + other.prefillMs,
            microdecoderMs: microdecoderMs + other.microdecoderMs,
            feedbackMs: feedbackMs + other.feedbackMs,
            talkerMs: talkerMs + other.talkerMs,
            codecActiveMs: codecActiveMs + other.codecActiveMs,
            codecBackpressureMs: codecBackpressureMs + other.codecBackpressureMs,
            codecTailMs: codecTailMs + other.codecTailMs,
            codecUserInitiatedQos: codecUserInitiatedQos && other.codecUserInitiatedQos,
            frames: frames + other.frames,
            teamPartitions: max(teamPartitions, other.teamPartitions)
        )
    }
}

struct SynthesisOutput: Sendable {
    let pcm: [Float]
    let profile: SynthesisProfile?
}

struct MultiVoiceSynthesisInput: Sendable {
    let speaker: [Float]
    var voicePack: PackedVoice? = nil

    /// Retain reference conditioning verbatim; only vector-only rows need a new handle.
    func batchVoice() throws -> PackedVoice {
        if let voicePack { return voicePack }
        return try PackedVoice(speaker: speaker)
    }
}

/// Immutable native conditioning stays alive for the entire async synthesis run.
final class PackedVoice: @unchecked Sendable {
    fileprivate let handle: OpaquePointer
    let vector: [Float]
    let usesReference: Bool

    init(data: Data) throws {
        let opened = data.withUnsafeBytes { bytes in
            ftts_voice_from_bytes(bytes.bindMemory(to: UInt8.self).baseAddress, bytes.count)
        }
        guard let opened else { throw EngineError.lastFromNative() }
        var vector = [Float](repeating: 0, count: Engine.speakerWidth)
        let code = vector.withUnsafeMutableBufferPointer {
            ftts_voice_vector(opened, $0.baseAddress)
        }
        let kind = ftts_voice_is_icl(opened)
        guard code == 0, kind >= 0 else {
            let error = EngineError.lastFromNative()
            ftts_voice_close(opened)
            throw error
        }
        handle = opened
        self.vector = vector
        usesReference = kind == 1
    }

    convenience init(speaker: [Float]) throws {
        guard speaker.count == Engine.speakerWidth, speaker.allSatisfy(\.isFinite) else {
            throw EngineError.native("a comparison voice has a damaged speaker vector")
        }
        var bytes = Data(capacity: speaker.count * MemoryLayout<UInt32>.size)
        for value in speaker {
            var bits = value.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { bytes.append(contentsOf: $0) }
        }
        try self.init(data: bytes)
    }

    deinit { ftts_voice_close(handle) }
}

/// A bounded, single-use text source that remains callable while Engine is speaking.
/// Append fragments verbatim; false means retry that entire fragment after yielding.
/// Finish exactly once, or cancel if the producer fails. A new utterance needs a new feed.
final class NativeTextFeed: @unchecked Sendable {
    fileprivate let handle: OpaquePointer
    private let byteCapacity: Int
    private let lock = NSLock()
    private var cancelled = false
    private var hasConsumer = false
    private var cancellationHandler: (@Sendable () -> Void)?

    init(
        maximumBytes: Int = Int(FTTS_TEXT_FEED_MAX_BYTES),
        maximumParts: Int = 32
    ) throws {
        guard (1...Int(FTTS_TEXT_FEED_MAX_BYTES)).contains(maximumBytes),
              (1...Int(FTTS_TEXT_FEED_MAX_PARTS)).contains(maximumParts) else {
            throw EngineError.native("text feed capacity is outside the supported bounds")
        }
        guard let opened = ftts_text_feed_new(maximumBytes, maximumParts) else {
            throw EngineError.lastFromNative()
        }
        handle = opened
        byteCapacity = maximumBytes
    }

    deinit { ftts_text_feed_free(handle) }

    /// Admission does not wait for input capacity or an inbox lock.
    @discardableResult
    func append(_ fragment: String) throws -> Bool {
        guard fragment.utf8.count <= byteCapacity else {
            throw EngineError.native("text fragment exceeds the feed's byte capacity")
        }
        let bytes = Array(fragment.utf8)
        let code = bytes.withUnsafeBufferPointer {
            ftts_text_feed_append(handle, $0.baseAddress, $0.count)
        }
        if code == FTTS_TEXT_FEED_FULL { return false }
        if code == FTTS_SYNTH_CANCELLED { throw EngineError.cancelled }
        guard code == 0 else { throw EngineError.lastFromNative() }
        return true
    }

    /// Finish does not require an unused inbox slot. Repeated finish is an error.
    func finish() throws {
        let code = ftts_text_feed_finish(handle)
        if code == FTTS_SYNTH_CANCELLED { throw EngineError.cancelled }
        guard code == 0 else { throw EngineError.lastFromNative() }
    }

    /// Also wakes the active playback sink through its registered cancellation hook.
    /// The hook runs outside this lock; repeated and recursive cancellation is safe.
    func cancel() {
        lock.lock()
        let first = !cancelled
        cancelled = true
        let callback = cancellationHandler
        lock.unlock()
        ftts_text_feed_cancel(handle)
        if first { callback?() }
    }

    // Engine installs this before its blocking native call. Kept internal so the
    // cancellation-to-playback contract can be tested without loading a model.
    func beginConsuming(onCancel: @escaping @Sendable () -> Void) throws {
        lock.lock()
        guard !hasConsumer else {
            lock.unlock()
            throw EngineError.native("a text feed can be consumed only once")
        }
        hasConsumer = true
        cancellationHandler = onCancel
        let wasCancelled = cancelled
        lock.unlock()
        if wasCancelled { onCancel() }
    }

    func endConsuming() {
        lock.lock()
        cancellationHandler = nil
        lock.unlock()
    }

    /// Early engine validation can fail before a callback box exists. Retire an
    /// otherwise unused feed so its producer cannot wait forever for capacity,
    /// while leaving any already active consumer entirely untouched.
    func cancelIfUnconsumed() {
        lock.lock()
        guard !hasConsumer else {
            lock.unlock()
            return
        }
        hasConsumer = true
        cancelled = true
        lock.unlock()
        ftts_text_feed_cancel(handle)
    }
}

struct EngineProgress: Sendable, Equatable {
    enum Kind: UInt32, Sendable {
        case stageStarted = 1
        case stageFinished = 2
        case unit = 3
        case admission = 4
        case health = 5
    }

    enum Stage: UInt32, Sendable {
        case modelBundle = 1
        case modelWeights = 2
        case runtime = 3
        case synthesis = 4
        case text = 5
        case frames = 6
        case codec = 7
        case resourceAdmission = 8
        case health = 9

        var shortLabel: String {
            switch self {
            case .modelBundle: "Reading specimen map"
            case .modelWeights: "Hydrating neural tissue"
            case .runtime: "Charging the runtime"
            case .synthesis: "Forging the voice"
            case .text: "Binding the utterance"
            case .frames: "Growing semantic frames"
            case .codec: "Turning frames into sound"
            case .resourceAdmission: "Checking memory headroom"
            case .health: "Watching signal health"
            }
        }
    }

    static let totalIsUpperBound: UInt32 = 1
    static let invalidatesOutput: UInt32 = 2

    let kind: Kind
    let stage: Stage
    let flags: UInt32
    let current: UInt64
    let total: UInt64
    let detail: UInt64
    let elapsedMilliseconds: Double

    var hasEstimatedTotal: Bool { flags & Self.totalIsUpperBound != 0 }
    var outputInvalid: Bool { flags & Self.invalidatesOutput != 0 }

    /// The packet callback reports the real codec cursor before this packet. Its total is
    /// unknown; do not infer generated frame counts from a possibly shortened tail packet.
    init(codecFrame: UInt64, packetSamples: Int, elapsedMilliseconds: Double) {
        kind = .unit
        stage = .codec
        flags = 0
        current = codecFrame
        total = 0
        detail = UInt64(packetSamples)
        self.elapsedMilliseconds = elapsedMilliseconds
    }

    init?(_ native: FttsProgressEvent) {
        guard native.abi_version == UInt32(FTTS_PROGRESS_ABI_VERSION),
              let kind = Kind(rawValue: native.kind),
              let stage = Stage(rawValue: native.stage)
        else { return nil }
        self.kind = kind
        self.stage = stage
        flags = native.flags
        current = native.current
        total = native.total
        detail = native.detail
        elapsedMilliseconds = native.elapsed_ms
    }
}

protocol EngineCancellationTarget: AnyObject {
    func requestCancellation()
}

private final class ProgressCallbackBox: EngineCancellationTarget, @unchecked Sendable {
    private let stateLock = NSLock()
    private let publicationLock = NSLock()
    private var cancellationRequested = false
    private let cancellation: NativeCancellation?
    let publish: @Sendable (EngineProgress) -> Void

    init(
        publish: @escaping @Sendable (EngineProgress) -> Void,
        cancellation: NativeCancellation? = nil
    ) {
        self.publish = publish
        self.cancellation = cancellation
    }

    func requestCancellation() {
        stateLock.lock()
        cancellationRequested = true
        stateLock.unlock()
        cancellation?.requestCancellation()
    }

    func callbackVerdict() -> Int32 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return cancellationRequested ? 1 : 0
    }

    func publishAndReturnVerdict(_ progress: EngineProgress) -> Int32 {
        // Generation and codec progress can arrive from different native threads.
        // Serialize publication so hosts observe one stable event order rather than
        // two racing callback streams. Cancellation has a separate lock: an app callback
        // must never be able to delay or deadlock the user's Cancel button.
        publicationLock.lock()
        publish(progress)
        publicationLock.unlock()
        return callbackVerdict()
    }
}

final class EngineCancellationController: @unchecked Sendable {
    private let lock = NSLock()
    private weak var active: (any EngineCancellationTarget)?

    func begin(_ box: any EngineCancellationTarget) throws {
        lock.lock()
        defer { lock.unlock() }
        // The UI cancels the owning Swift task before signaling this controller.
        // A queued operation observes the task flag, while an operation that
        // wins registration receives the signal through its native callback.
        guard !Task.isCancelled else { throw EngineError.cancelled }
        active = box
    }

    func end(_ box: any EngineCancellationTarget) {
        lock.lock()
        if active === box { active = nil }
        lock.unlock()
    }

    func cancel() {
        lock.lock()
        let box = active
        lock.unlock()
        box?.requestCancellation()
    }
}

/// Owns one operation's cancellation handle through its synchronous native call.
/// Cancellation may arrive while the actor is blocked inside loading or enrollment;
/// it shares only the thread-safe token and never borrows the actor's engine handle.
private final class NativeCancellation: EngineCancellationTarget, @unchecked Sendable {
    let handle: OpaquePointer

    init() throws {
        guard let token = ftts_cancellation_new() else { throw EngineError.lastFromNative() }
        handle = token
    }

    func requestCancellation() { ftts_cancellation_request(handle) }
    deinit { ftts_cancellation_free(handle) }
}

private final class MultiVoiceCallbackBox: EngineCancellationTarget, @unchecked Sendable {
    private let stateLock = NSLock()
    private let publicationLock = NSLock()
    private var cancellationRequested = false
    private var publishedVoices = 0
    private var lastProgressIndex: Int?

    var failedVoiceIndex: Int? {
        publicationLock.lock()
        defer { publicationLock.unlock() }
        // A shared preparation/ABI failure occurs before any per-voice callback.
        // Propagate it to the session without retrying the same plan for every row.
        return publishedVoices > 0 || lastProgressIndex == publishedVoices ? publishedVoices : nil
    }

    let publishProgress: @Sendable (Int, EngineProgress) -> Void
    let publishVoice: @Sendable (Int, SynthesisOutput) -> Void

    init(
        publishProgress: @escaping @Sendable (Int, EngineProgress) -> Void,
        publishVoice: @escaping @Sendable (Int, SynthesisOutput) -> Void
    ) {
        self.publishProgress = publishProgress
        self.publishVoice = publishVoice
    }

    func requestCancellation() {
        stateLock.lock()
        cancellationRequested = true
        stateLock.unlock()
    }

    func callbackVerdict() -> Int32 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return cancellationRequested ? 1 : 0
    }

    func publishAndReturnVerdict(index: Int, progress: EngineProgress) -> Int32 {
        publicationLock.lock()
        lastProgressIndex = index
        publishProgress(index, progress)
        publicationLock.unlock()
        return callbackVerdict()
    }

    func publishAndReturnVerdict(index: Int, output: SynthesisOutput) -> Int32 {
        publicationLock.lock()
        publishVoice(index, output)
        publishedVoices += 1
        publicationLock.unlock()
        return callbackVerdict()
    }
}

/// A comparison cohort can fail one row while delivering the others. Keep its
/// cancellation token alive until native work and every borrowed callback return.
private final class BatchedVoiceCallbackBox: EngineCancellationTarget, @unchecked Sendable {
    private let stateLock = NSLock()
    private let publicationLock = NSLock()
    private var cancellationRequested = false
    private var settledIndices: Set<Int> = []
    private var failedRows = 0
    private var callbackFailure: String?
    private let expectedRows: Int
    let cancellation: OpaquePointer

    private let publishProgress: @Sendable (Int, EngineProgress) -> Void
    private let publishVoice: @Sendable (Int, SynthesisOutput) -> Void
    private let publishFailure: (@Sendable (Int, String) -> Void)?

    init(
        expectedRows: Int,
        publishProgress: @escaping @Sendable (Int, EngineProgress) -> Void,
        publishVoice: @escaping @Sendable (Int, SynthesisOutput) -> Void,
        publishFailure: (@Sendable (Int, String) -> Void)?
    ) throws {
        guard let token = ftts_cancellation_new() else {
            throw EngineError.lastFromNative()
        }
        cancellation = token
        self.expectedRows = expectedRows
        self.publishProgress = publishProgress
        self.publishVoice = publishVoice
        self.publishFailure = publishFailure
    }

    deinit { ftts_cancellation_free(cancellation) }

    var settledCount: Int {
        publicationLock.lock()
        defer { publicationLock.unlock() }
        return settledIndices.count
    }

    var failureCount: Int {
        publicationLock.lock()
        defer { publicationLock.unlock() }
        return failedRows
    }

    var failureDescription: String? {
        publicationLock.lock()
        defer { publicationLock.unlock() }
        return callbackFailure
    }

    func requestCancellation() {
        stateLock.lock()
        cancellationRequested = true
        stateLock.unlock()
        ftts_cancellation_request(cancellation)
    }

    func callbackVerdict() -> Int32 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return cancellationRequested ? 1 : 0
    }

    private func publish(index: Int, finishesVoice: Bool, _ body: () -> Void) -> Int32 {
        publicationLock.lock()
        guard callbackVerdict() == 0 else {
            publicationLock.unlock()
            return 1
        }
        guard (0..<expectedRows).contains(index),
              !finishesVoice || settledIndices.insert(index).inserted
        else {
            callbackFailure = "native comparison returned an invalid or duplicate voice index"
            publicationLock.unlock()
            requestCancellation()
            return 1
        }
        body()
        publicationLock.unlock()
        return callbackVerdict()
    }

    func publishAndReturnVerdict(index: Int, progress: EngineProgress) -> Int32 {
        publish(index: index, finishesVoice: false) {
            publishProgress(index, progress)
        }
    }

    func publishAndReturnVerdict(index: Int, output: SynthesisOutput) -> Int32 {
        publish(index: index, finishesVoice: true) {
            publishVoice(index, output)
        }
    }

    func publishAndReturnVerdict(index: Int, message: String) -> Int32 {
        publish(index: index, finishesVoice: true) {
            publishFailure?(index, message)
            failedRows += 1
        }
    }
}

/// Owns copies of borrowed native packets and forwards them synchronously to a sink.
/// Cancellation must never wait for the sink: it can be blocked on playback capacity.
private final class StreamingPacketBox: EngineCancellationTarget, @unchecked Sendable {
    private let lock = NSLock()
    private var packets: [[Float]] = []
    private var firstPacketUptimeNanos: UInt64 = 0
    private var cancellationRequested = false
    private var failure: Error?
    private let started = DispatchTime.now().uptimeNanoseconds
    private let onPacket: @Sendable ([Float]) throws -> Void
    private let onCancel: @Sendable () -> Void
    private let onProgress: @Sendable (EngineProgress) -> Void
    let cancellation: OpaquePointer

    init(
        onPacket: @escaping @Sendable ([Float]) throws -> Void = { _ in },
        onCancel: @escaping @Sendable () -> Void = {},
        onProgress: @escaping @Sendable (EngineProgress) -> Void = { _ in }
    ) throws {
        guard let handle = ftts_cancellation_new() else {
            throw EngineError.lastFromNative()
        }
        cancellation = handle
        self.onPacket = onPacket
        self.onCancel = onCancel
        self.onProgress = onProgress
    }

    deinit { ftts_cancellation_free(cancellation) }

    func accept(_ samples: UnsafeBufferPointer<Float>, frameIndex: UInt64) -> Int32 {
        let copy = Array(samples)
        let now = DispatchTime.now().uptimeNanoseconds
        lock.lock()
        guard !cancellationRequested else {
            lock.unlock()
            return 1
        }
        if firstPacketUptimeNanos == 0 { firstPacketUptimeNanos = now }
        lock.unlock()

        do {
            // The sink may wait for a bounded playback slot. Keep the cancellation
            // lock free so Cancel can release that wait from another thread.
            try onPacket(copy)
        } catch {
            lock.lock()
            if !(error is CancellationError), failure == nil { failure = error }
            lock.unlock()
            requestCancellation()
            return 1
        }

        lock.lock()
        guard !cancellationRequested else {
            lock.unlock()
            return 1
        }
        packets.append(copy)
        lock.unlock()
        onProgress(EngineProgress(
            codecFrame: frameIndex,
            packetSamples: copy.count,
            elapsedMilliseconds: Double(now - started) / 1_000_000
        ))
        return 0
    }

    func requestCancellation() {
        lock.lock()
        let firstRequest = !cancellationRequested
        cancellationRequested = true
        lock.unlock()
        ftts_cancellation_request(cancellation)
        if firstRequest { onCancel() }
    }

    func wasCancelled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancellationRequested
    }

    func callbackFailure() -> Error? {
        lock.lock()
        defer { lock.unlock() }
        return failure
    }

    /// Joined PCM and the first packet's monotonic uptime (0 when none arrived).
    func receipt() -> (pcm: [Float], firstPacketUptimeNanos: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        return (packets.flatMap { $0 }, firstPacketUptimeNanos)
    }
}

private let nativeProgressCallback: @convention(c) (
    UnsafeMutableRawPointer?, UnsafePointer<FttsProgressEvent>?
) -> Int32 = { context, eventPointer in
    guard let context, let eventPointer else { return 0 }
    let box = Unmanaged<ProgressCallbackBox>.fromOpaque(context).takeUnretainedValue()
    if let progress = EngineProgress(eventPointer.pointee) {
        return box.publishAndReturnVerdict(progress)
    }
    return box.callbackVerdict()
}

private let nativeMultiVoiceProgressCallback: @convention(c) (
    UnsafeMutableRawPointer?, Int, UnsafePointer<FttsProgressEvent>?
) -> Int32 = { context, voiceIndex, eventPointer in
    guard let context, let eventPointer else { return 0 }
    let box = Unmanaged<MultiVoiceCallbackBox>.fromOpaque(context).takeUnretainedValue()
    if let progress = EngineProgress(eventPointer.pointee) {
        return box.publishAndReturnVerdict(index: voiceIndex, progress: progress)
    }
    return box.callbackVerdict()
}

private let nativeMultiVoiceResultCallback: @convention(c) (
    UnsafeMutableRawPointer?, Int, UnsafePointer<Float>?, Int, UnsafePointer<CChar>?
) -> Int32 = { context, voiceIndex, pcmPointer, length, profilePointer in
    guard let context, let pcmPointer, length > 0 else { return 1 }
    let box = Unmanaged<MultiVoiceCallbackBox>.fromOpaque(context).takeUnretainedValue()
    let profile = profilePointer.flatMap { pointer in
        try? JSONDecoder().decode(
            SynthesisProfile.self,
            from: Data(String(cString: pointer).utf8)
        )
    }
    let output = SynthesisOutput(
        pcm: Array(UnsafeBufferPointer(start: pcmPointer, count: length)),
        profile: profile
    )
    return box.publishAndReturnVerdict(index: voiceIndex, output: output)
}

private let nativeBatchedVoiceProgressCallback: @convention(c) (
    UnsafeMutableRawPointer?, Int, UnsafePointer<FttsProgressEvent>?
) -> Int32 = { context, voiceIndex, eventPointer in
    guard let context, let eventPointer else { return 0 }
    let box = Unmanaged<BatchedVoiceCallbackBox>.fromOpaque(context).takeUnretainedValue()
    if let progress = EngineProgress(eventPointer.pointee) {
        return box.publishAndReturnVerdict(index: voiceIndex, progress: progress)
    }
    return box.callbackVerdict()
}

private let nativeBatchedVoiceResultCallback: @convention(c) (
    UnsafeMutableRawPointer?, Int, UnsafePointer<Float>?, Int, UnsafePointer<CChar>?
) -> Int32 = { context, voiceIndex, pcmPointer, length, _ in
    guard let context, let pcmPointer, length > 0 else { return 1 }
    let box = Unmanaged<BatchedVoiceCallbackBox>.fromOpaque(context).takeUnretainedValue()
    // Cohort timings describe shared work and cannot populate a singleton profile.
    let output = SynthesisOutput(
        pcm: Array(UnsafeBufferPointer(start: pcmPointer, count: length)),
        profile: nil
    )
    return box.publishAndReturnVerdict(index: voiceIndex, output: output)
}

private let nativeBatchedVoiceFailureCallback: @convention(c) (
    UnsafeMutableRawPointer?, Int, UnsafePointer<CChar>?
) -> Int32 = { context, voiceIndex, messagePointer in
    guard let context, let messagePointer else { return 1 }
    let box = Unmanaged<BatchedVoiceCallbackBox>.fromOpaque(context).takeUnretainedValue()
    return box.publishAndReturnVerdict(
        index: voiceIndex, message: String(cString: messagePointer)
    )
}

private let nativeStreamingPacketCallback: @convention(c) (
    UnsafeMutableRawPointer?, UnsafePointer<Float>?, Int, UInt64
) -> Int32 = { context, samples, length, frameIndex in
    guard let context, let samples, length > 0 else { return 1 }
    let box = Unmanaged<StreamingPacketBox>.fromOpaque(context).takeUnretainedValue()
    return box.accept(UnsafeBufferPointer(start: samples, count: length), frameIndex: frameIndex)
}

enum EngineError: LocalizedError {
    case native(String)
    case cancelled
    var errorDescription: String? {
        switch self {
        case .native(let message): message
        case .cancelled: "operation cancelled"
        }
    }

    static func lastFromNative() -> EngineError {
        .native(String(cString: ftts_last_error_message()))
    }
}

/// Rejects lifecycle commands that arrive at the engine actor after a newer command.
///
/// Callers create tokens on the main actor before spawning unstructured tasks. Actor
/// mailbox order between those tasks is intentionally unspecified, so task creation order
/// alone cannot keep a delayed memory-pressure unload from closing a newly warmed engine.
struct EngineLifecycleFence {
    private(set) var latestToken: UInt64 = 0

    mutating func accept(_ token: UInt64) -> Bool {
        guard token >= latestToken else { return false }
        latestToken = token
        return true
    }
}

/// Identifies one background interval so a delayed eviction from an older interval
/// cannot unload an engine after the user has already returned to the app.
struct EngineWarmRetentionFence {
    private(set) var generation: UInt64 = 0
    private(set) var isBackground = false

    mutating func enterBackground() -> UInt64 {
        generation &+= 1
        isBackground = true
        return generation
    }

    mutating func enterForeground() {
        generation &+= 1
        isBackground = false
    }

    mutating func invalidateEvictionToken() {
        generation &+= 1
    }

    func permitsEviction(token: UInt64) -> Bool {
        isBackground && token == generation
    }
}

/// All engine access lives here. The Rust handle is not thread-safe; an actor's
/// serialization is the whole safety argument, so no engine call may leave this type.
actor Engine {
    static let speakerWidth = Int(FTTS_SPEAKER_WIDTH)
    static let maximumVoiceBatchSize = Int(FTTS_MAX_VOICE_BATCH_SIZE)
    private var handle: OpaquePointer?
    private var lifecycleFence = EngineLifecycleFence()
    nonisolated private let cancellationController = EngineCancellationController()

    static func presets() -> [Preset] {
        let json = String(cString: ftts_presets_json())
        return (try? JSONDecoder().decode([Preset].self, from: Data(json.utf8))) ?? []
    }

    static func presetVector(named name: String) throws -> [Float] {
        var out = [Float](repeating: 0, count: speakerWidth)
        let code = out.withUnsafeMutableBufferPointer { buffer in
            ftts_preset_vector(name, buffer.baseAddress)
        }
        guard code == 0 else { throw EngineError.lastFromNative() }
        return out
    }

    var isLoaded: Bool { handle != nil }

    /// Hydrates the model. Multi-second; callers show progress copy of their own.
    func load(
        modelDirectory: URL,
        lifecycleToken: UInt64,
        onProgress: @escaping @Sendable (EngineProgress) -> Void = { _ in }
    ) async throws {
        guard !Task.isCancelled else { throw EngineError.cancelled }
        let cancellation = try NativeCancellation()
        let callback = ProgressCallbackBox(publish: onProgress, cancellation: cancellation)
        try await withTaskCancellationHandler {
            // Recheck ownership inside the operation, after entering the async
            // cancellation scope, so queued lifecycle changes retain their fence.
            guard !Task.isCancelled else { throw EngineError.cancelled }
            guard lifecycleFence.accept(lifecycleToken) else { throw EngineError.cancelled }
            guard handle == nil else { return }
            try cancellationController.begin(callback)
            defer { cancellationController.end(callback) }
            let context = Unmanaged.passUnretained(callback).toOpaque()
            guard let opened = ftts_engine_open_with_cancellation(
                modelDirectory.path,
                nativeProgressCallback,
                context,
                cancellation.handle
            ) else {
                if callback.callbackVerdict() != 0 || Task.isCancelled { throw EngineError.cancelled }
                throw EngineError.lastFromNative()
            }
            // Cancellation can race the native success boundary. The owning task
            // closes any late result before the actor makes it available for reuse.
            guard callback.callbackVerdict() == 0, !Task.isCancelled else {
                ftts_engine_close(opened)
                throw EngineError.cancelled
            }
            handle = opened
        } onCancel: {
            callback.requestCancellation()
        }
    }

    /// Drops the model, freeing its ~2.3 GB of heap. Safe to call at any idle moment.
    func unload(lifecycleToken: UInt64) {
        // An older unstructured unload may reach this actor after a newer load. The
        // lifecycle fence makes that delayed command a no-op instead of tearing down
        // the engine underneath its new owner.
        guard lifecycleFence.accept(lifecycleToken) else { return }
        if let handle {
            ftts_engine_close(handle)
        }
        handle = nil
    }

    func synthesize(
        text: String,
        speaker: [Float],
        seed: UInt64,
        language: SynthesisLanguage = .english,
        voicePack: PackedVoice? = nil,
        onProgress: @escaping @Sendable (EngineProgress) -> Void = { _ in }
    ) throws -> SynthesisOutput {
        guard !Task.isCancelled else { throw EngineError.cancelled }
        guard !text.utf8.contains(0) else {
            throw EngineError.native("utterance contains an unsupported NUL character")
        }
        guard let handle else { throw EngineError.native("engine not loaded") }
        guard speaker.count == Self.speakerWidth else {
            throw EngineError.native("speaker vector has wrong width")
        }
        guard ftts_engine_set_language(handle, language.rawValue) == 0 else {
            throw EngineError.lastFromNative()
        }
        var pcm: UnsafeMutablePointer<Float>?
        var length = 0
        let callback = ProgressCallbackBox(publish: onProgress)
        try cancellationController.begin(callback)
        defer { cancellationController.end(callback) }
        let context = Unmanaged.passUnretained(callback).toOpaque()
        let code: Int32
        if let voicePack {
            code = withExtendedLifetime(voicePack) {
                ftts_synthesize_voice_with_progress(
                    handle, text, voicePack.handle, seed,
                    nativeProgressCallback, context, &pcm, &length
                )
            }
        } else {
            code = speaker.withUnsafeBufferPointer { buffer in
                ftts_synthesize_with_progress(
                    handle, text, buffer.baseAddress, buffer.count, seed,
                    nativeProgressCallback, context, &pcm, &length
                )
            }
        }
        if code == FTTS_SYNTH_CANCELLED { throw EngineError.cancelled }
        guard code == 0, let pcm else { throw EngineError.lastFromNative() }
        defer { ftts_pcm_free(pcm, length) }
        let profileJSON = String(cString: ftts_last_synthesis_profile_json(handle))
        let profile = try? JSONDecoder().decode(
            SynthesisProfile.self,
            from: Data(profileJSON.utf8)
        )
        return SynthesisOutput(
            pcm: Array(UnsafeBufferPointer(start: pcm, count: length)),
            profile: profile
        )
    }

    /// Copies each decoded packet before returning its borrowed native storage.
    /// The synchronous sink runs on the decode thread and may apply backpressure;
    /// onCancel must promptly wake it. Returns the same PCM accepted by that sink
    /// and the measured monotonic time to the first native packet.
    func synthesizeStreaming(
        text: String,
        speaker: [Float],
        seed: UInt64,
        packetFrames: Int,
        language: SynthesisLanguage = .english,
        voicePack: PackedVoice? = nil,
        onPacket: @escaping @Sendable ([Float]) throws -> Void = { _ in },
        onCancel: @escaping @Sendable () -> Void = {},
        onProgress: @escaping @Sendable (EngineProgress) -> Void = { _ in }
    ) throws -> (pcm: [Float], firstAudioNanos: UInt64) {
        guard !Task.isCancelled else { throw EngineError.cancelled }
        guard !text.utf8.contains(0) else {
            throw EngineError.native("utterance contains an unsupported NUL character")
        }
        guard let handle else { throw EngineError.native("engine not loaded") }
        guard speaker.count == Self.speakerWidth else {
            throw EngineError.native("speaker vector has wrong width")
        }
        guard ftts_engine_set_language(handle, language.rawValue) == 0 else {
            throw EngineError.lastFromNative()
        }
        let box = try StreamingPacketBox(
            onPacket: onPacket, onCancel: onCancel, onProgress: onProgress
        )
        try cancellationController.begin(box)
        defer { cancellationController.end(box) }
        let startUptime = DispatchTime.now().uptimeNanoseconds
        let context = Unmanaged.passUnretained(box).toOpaque()
        let code: Int32
        if let voicePack {
            code = withExtendedLifetime(voicePack) {
                ftts_synthesize_voice_streaming(
                    handle, text, voicePack.handle, seed, packetFrames,
                    nativeStreamingPacketCallback, context, box.cancellation
                )
            }
        } else {
            code = speaker.withUnsafeBufferPointer { buffer in
                ftts_synthesize_streaming_with_cancellation(
                    handle, text, buffer.baseAddress, buffer.count, seed, packetFrames,
                    nativeStreamingPacketCallback, context, box.cancellation
                )
            }
        }
        if let failure = box.callbackFailure() { throw failure }
        if code == FTTS_SYNTH_CANCELLED || box.wasCancelled() || Task.isCancelled {
            box.requestCancellation()
            throw EngineError.cancelled
        }
        guard code == 0 else {
            let error = EngineError.lastFromNative()
            box.requestCancellation()
            throw error
        }
        let receipt = box.receipt()
        guard receipt.firstPacketUptimeNanos > 0 else {
            box.requestCancellation()
            throw EngineError.native("streaming synthesis delivered no packets")
        }
        return (
            pcm: receipt.pcm,
            firstAudioNanos: receipt.firstPacketUptimeNanos - startUptime
        )
    }

    /// Speak while a separate task appends text to the feed. Input stays bounded
    /// and preserves ordinary tokenization across fragment boundaries. The sink
    /// runs on this engine owner thread and must wake promptly when onCancel runs.
    /// Producers must retry append == false, finish after their last accepted
    /// fragment, and cancel on upstream failure; they must not call the engine actor.
    func synthesizeTextStream(
        feed: NativeTextFeed,
        speaker: [Float],
        seed: UInt64,
        packetFrames: Int = 1,
        language: SynthesisLanguage = .english,
        voicePack: PackedVoice? = nil,
        onPacket: @escaping @Sendable ([Float]) throws -> Void = { _ in },
        onCancel: @escaping @Sendable () -> Void = {},
        onProgress: @escaping @Sendable (EngineProgress) -> Void = { _ in }
    ) throws -> (pcm: [Float], firstAudioNanos: UInt64) {
        var ownsFeed = false
        do {
            guard !Task.isCancelled else { throw EngineError.cancelled }
            guard let handle else { throw EngineError.native("engine not loaded") }
            guard speaker.count == Self.speakerWidth else {
                throw EngineError.native("speaker vector has wrong width")
            }
            guard (1...1024).contains(packetFrames) else {
                throw EngineError.native("packet size must be between 1 and 1024 frames")
            }
            guard ftts_engine_set_language(handle, language.rawValue) == 0 else {
                throw EngineError.lastFromNative()
            }
            let box = try StreamingPacketBox(
                onPacket: onPacket,
                onCancel: { feed.cancel(); onCancel() },
                onProgress: onProgress
            )
            try feed.beginConsuming { [weak box] in box?.requestCancellation() }
            ownsFeed = true
            defer { feed.endConsuming() }
            // Only expose the cancellation box after this call owns the feed.
            // A rejected consumer on another engine must never cancel its owner.
            try cancellationController.begin(box)
            defer { cancellationController.end(box) }
            let startUptime = DispatchTime.now().uptimeNanoseconds
            let context = Unmanaged.passUnretained(box).toOpaque()
            let code: Int32 = withExtendedLifetime(feed) {
                if let voicePack {
                    return withExtendedLifetime(voicePack) {
                        ftts_synthesize_voice_text_stream(
                            handle, feed.handle, voicePack.handle, seed, packetFrames,
                            nativeStreamingPacketCallback, context
                        )
                    }
                }
                return speaker.withUnsafeBufferPointer { buffer in
                    ftts_synthesize_text_stream(
                        handle, feed.handle, buffer.baseAddress, buffer.count, seed, packetFrames,
                        nativeStreamingPacketCallback, context
                    )
                }
            }
            if let failure = box.callbackFailure() { throw failure }
            if code == FTTS_SYNTH_CANCELLED || box.wasCancelled() || Task.isCancelled {
                box.requestCancellation()
                throw EngineError.cancelled
            }
            guard code == 0 else {
                let error = EngineError.lastFromNative()
                box.requestCancellation()
                throw error
            }
            let receipt = box.receipt()
            guard receipt.firstPacketUptimeNanos > 0 else {
                throw EngineError.native("text-stream synthesis delivered no packets")
            }
            return (
                pcm: receipt.pcm,
                firstAudioNanos: receipt.firstPacketUptimeNanos - startUptime
            )
        } catch {
            // A rejected second consumer must not cancel the first consumer's feed.
            if ownsFeed { feed.cancel() } else { feed.cancelIfUnconsumed() }
            onCancel()
            throw error
        }
    }

    /// Live playback uses one-frame packets and preserves the chosen target language
    /// and complete imported voice conditioning. The result is exactly the streamed
    /// raw PCM; final mastering/denoising would change audio already heard.
    func synthesizeLive(
        text: String,
        speaker: [Float],
        seed: UInt64,
        language: SynthesisLanguage = .english,
        voicePack: PackedVoice? = nil,
        onPacket: @escaping @Sendable ([Float]) throws -> Void,
        onCancel: @escaping @Sendable () -> Void,
        onProgress: @escaping @Sendable (EngineProgress) -> Void = { _ in }
    ) throws -> SynthesisOutput {
        do {
            let output = try synthesizeStreaming(
                text: text, speaker: speaker, seed: seed, packetFrames: 1,
                language: language, voicePack: voicePack,
                onPacket: onPacket, onCancel: onCancel, onProgress: onProgress
            )
            guard let handle else { throw EngineError.native("engine not loaded") }
            let profileJSON = String(cString: ftts_last_synthesis_profile_json(handle))
            let profile = try? JSONDecoder().decode(
                SynthesisProfile.self,
                from: Data(profileJSON.utf8)
            )
            return SynthesisOutput(pcm: output.pcm, profile: profile)
        } catch {
            // Early input/native failures also release a sink created before this call.
            // Cancellation hooks are deliberately idempotent.
            onCancel()
            throw error
        }
    }

    /// Compare the same utterance and seed across every supplied voice. Vector-only
    /// comparisons share one native text preparation; imported reference-conditioned
    /// voices retain their individual transcript and codec prefix for each decode.
    /// An explicit batchSize of 2–6 shares generator/codec work within bounded
    /// cohorts, including mixed vector and reference-conditioned voices.
    /// Results arrive when the cohort settles; memory use and latency
    /// differ from the default serial path, without a guaranteed speed improvement.
    func synthesizeMany(
        text: String,
        voices: [MultiVoiceSynthesisInput],
        seed: UInt64,
        language: SynthesisLanguage = .english,
        batchSize: Int = 1,
        onProgress: @escaping @Sendable (Int, EngineProgress) -> Void = { _, _ in },
        onFailure: (@Sendable (Int, String) -> Void)? = nil,
        onVoice: @escaping @Sendable (Int, SynthesisOutput) -> Void
    ) throws {
        guard !Task.isCancelled else { throw EngineError.cancelled }
        guard (1...Self.maximumVoiceBatchSize).contains(batchSize) else {
            throw EngineError.native("comparison group size must be between 1 and \(FTTS_MAX_VOICE_BATCH_SIZE)")
        }
        guard !text.utf8.contains(0) else {
            throw EngineError.native("utterance contains an unsupported NUL character")
        }
        guard let handle else { throw EngineError.native("engine not loaded") }
        guard !voices.isEmpty else {
            throw EngineError.native("choose at least one voice to compare")
        }
        guard voices.allSatisfy({ input in
            input.speaker.count == Self.speakerWidth && input.speaker.allSatisfy(\.isFinite)
        }) else {
            throw EngineError.native("a comparison voice has a damaged speaker vector")
        }
        guard ftts_engine_set_language(handle, language.rawValue) == 0 else {
            throw EngineError.lastFromNative()
        }

        if batchSize > 1 {
            try synthesizeManyBatched(
                handle: handle, text: text, voices: voices, seed: seed, batchSize: batchSize,
                onProgress: onProgress, onFailure: onFailure, onVoice: onVoice
            )
            return
        }

        if voices.contains(where: { $0.voicePack != nil }) {
            // Each reference-conditioned voice has its own transcript and codec prefix.
            for (index, voice) in voices.enumerated() {
                try Task.checkCancellation()
                do {
                    let output = try synthesize(
                        text: text, speaker: voice.speaker, seed: seed, language: language,
                        voicePack: voice.voicePack,
                        onProgress: { onProgress(index, $0) }
                    )
                    try Task.checkCancellation()
                    onVoice(index, output)
                } catch {
                    try Task.checkCancellation()
                    if case EngineError.cancelled = error { throw error }
                    guard let onFailure else { throw error }
                    onFailure(index, error.localizedDescription)
                }
            }
            return
        }

        let flatSpeakers = voices.flatMap(\.speaker)
        var next = 0
        while next < voices.count {
            try Task.checkCancellation()
            let first = next
            let callback = MultiVoiceCallbackBox(
                publishProgress: { onProgress(first + $0, $1) },
                publishVoice: { onVoice(first + $0, $1) }
            )
            try cancellationController.begin(callback)
            defer { cancellationController.end(callback) }
            let context = Unmanaged.passUnretained(callback).toOpaque()
            let code = flatSpeakers.withUnsafeBufferPointer { speakers in
                let remaining = UnsafeBufferPointer(rebasing: speakers[(first * Self.speakerWidth)...])
                return ftts_synthesize_many_with_progress(
                    handle, text, remaining.baseAddress, remaining.count, voices.count - first,
                    seed, nativeMultiVoiceProgressCallback, nativeMultiVoiceResultCallback, context)
            }
            if code == FTTS_SYNTH_CANCELLED { throw EngineError.cancelled }
            guard code != 0 else { return }
            let error = EngineError.lastFromNative()
            try Task.checkCancellation()
            // The native shim publishes one result per completed row, in order,
            // and stops at the first error. Neither replay successful rows nor
            // discard the speakers after the one that failed.
            guard let onFailure, let row = callback.failedVoiceIndex else { throw error }
            let failed = first + row
            guard voices.indices.contains(failed) else { throw error }
            onFailure(failed, error.localizedDescription)
            next = failed + 1
        }
    }

    private func synthesizeManyBatched(
        handle: OpaquePointer,
        text: String,
        voices: [MultiVoiceSynthesisInput],
        seed: UInt64,
        batchSize: Int,
        onProgress: @escaping @Sendable (Int, EngineProgress) -> Void,
        onFailure: (@Sendable (Int, String) -> Void)?,
        onVoice: @escaping @Sendable (Int, SynthesisOutput) -> Void
    ) throws {
        let callLimit = Int(FTTS_MAX_COMPARISON_VOICES)
        for first in stride(from: 0, to: voices.count, by: callLimit) {
            try Task.checkCancellation()
            let end = min(voices.count, first + callLimit)
            let count = end - first
            let inputs = voices[first..<end]
            let retainedVoices = inputs.contains(where: { $0.voicePack != nil })
                ? try inputs.map { try $0.batchVoice() } : nil
            let callback = try BatchedVoiceCallbackBox(
                expectedRows: count,
                publishProgress: { onProgress(first + $0, $1) },
                publishVoice: { onVoice(first + $0, $1) },
                publishFailure: { onFailure?(first + $0, $1) }
            )
            try cancellationController.begin(callback)
            defer { cancellationController.end(callback) }
            let context = Unmanaged.passUnretained(callback).toOpaque()
            let code: Int32
            if let retainedVoices {
                let handles: [OpaquePointer?] = retainedVoices.map { $0.handle }
                code = withExtendedLifetime(retainedVoices) {
                    handles.withUnsafeBufferPointer { handles in
                        ftts_synthesize_voices_batched_with_progress(
                            handle, text, handles.baseAddress, count, seed, batchSize,
                            nativeBatchedVoiceProgressCallback, nativeBatchedVoiceResultCallback,
                            nativeBatchedVoiceFailureCallback, context, callback.cancellation
                        )
                    }
                }
            } else {
                let flatSpeakers = inputs.flatMap(\.speaker)
                code = flatSpeakers.withUnsafeBufferPointer { speakers in
                    ftts_synthesize_many_batched_with_progress(
                        handle, text, speakers.baseAddress, speakers.count, count, seed, batchSize,
                        nativeBatchedVoiceProgressCallback, nativeBatchedVoiceResultCallback,
                        nativeBatchedVoiceFailureCallback, context, callback.cancellation
                    )
                }
            }
            if let failure = callback.failureDescription { throw EngineError.native(failure) }
            if code == FTTS_SYNTH_CANCELLED { throw EngineError.cancelled }
            try Task.checkCancellation()
            if code != 0 {
                let error = EngineError.lastFromNative()
                // A row failure is already reported, and all healthy peers are
                // delivered. A global failure leaves rows unsettled and must throw.
                guard onFailure != nil, callback.settledCount == count,
                      callback.failureCount > 0
                else { throw error }
            } else if callback.settledCount != count {
                throw EngineError.native("native comparison returned incomplete voice results")
            }
        }
    }

    /// Thread-safe and nonisolated so a main-actor Cancel button can signal a native
    /// synchronous call while the engine actor itself is occupied by that call.
    nonisolated func cancelCurrentWork() {
        cancellationController.cancel()
    }

    /// Whether the neural denoiser artifact is in the model directory — asked of the
    /// engine itself, the same check its enrollment pipeline makes.
    var denoiseAvailable: Bool {
        guard let handle else { return false }
        return ftts_denoise_available(handle) == 1
    }

    /// Runs the neural denoiser over mono 24 kHz PCM. Throws when unavailable or on
    /// failure; callers keep their original audio in that case.
    func denoise(pcm samples: [Float]) throws -> [Float] {
        guard !Task.isCancelled else { throw EngineError.cancelled }
        guard let handle else { throw EngineError.native("engine not loaded") }
        var cleaned: UnsafeMutablePointer<Float>?
        let code = samples.withUnsafeBufferPointer { buffer in
            ftts_denoise(handle, buffer.baseAddress, buffer.count, &cleaned)
        }
        guard code == 0, let cleaned else { throw EngineError.lastFromNative() }
        defer { ftts_pcm_free(cleaned, samples.count) }
        return Array(UnsafeBufferPointer(start: cleaned, count: samples.count))
    }

    /// Rank the raw microphone signal before trimming, mastering, or denoising.
    /// This operation needs no engine handle and can run off the main actor.
    static func selectReferenceSegment(in samples: [Float]) throws -> [Float] {
        guard !samples.isEmpty else { throw EngineError.native("recording is empty") }
        var start = 0
        var end = 0
        let status = samples.withUnsafeBufferPointer { input in
            ftts_select_reference_segment(input.baseAddress, input.count, &start, &end)
        }
        guard status == 0 else { throw EngineError.lastFromNative() }
        guard start >= 0, start < end, end <= samples.count else {
            throw EngineError.native("invalid reference excerpt coordinates")
        }
        if start == 0, end == samples.count { return samples }
        return Array(samples[start..<end])
    }

    func enrollReference(
        pcm samples: [Float], transcript: String, consentAttested: Bool
    ) throws -> ImportedVoiceArtifact {
        guard consentAttested else { throw EngineError.native("confirm the words and voice permission") }
        guard (1...720_000).contains(samples.count),
              (1...65_536).contains(transcript.utf8.count) else {
            throw EngineError.native("reference enrollment needs up to 30 seconds of audio and its transcript")
        }
        guard let handle else { throw EngineError.native("engine not loaded") }
        let token = try NativeCancellation()
        try cancellationController.begin(token)
        defer { cancellationController.end(token) }
        var native: OpaquePointer?
        let status = samples.withUnsafeBufferPointer { audio in
            Array(transcript.utf8).withUnsafeBufferPointer { words in
                ftts_enroll_icl_voice(handle, audio.baseAddress, audio.count, words.baseAddress,
                                      words.count, token.handle, &native)
            }
        }
        if status == FTTS_SYNTH_CANCELLED { throw EngineError.cancelled }
        guard status == 0, let native else { throw EngineError.lastFromNative() }
        defer { ftts_voice_close(native) }
        try Task.checkCancellation()
        var bytes: UnsafeMutablePointer<UInt8>?
        var count = 0
        guard ftts_voice_export_enrolled_private(native, consentAttested ? 1 : 0, &bytes, &count) == 0,
              let bytes else { throw EngineError.lastFromNative() }
        defer { ftts_voice_bytes_free(bytes, count) }
        let data = Data(bytes: bytes, count: count)
        let voice = try PackedVoice(data: data)
        guard voice.usesReference else { throw EngineError.native("the exported voice has no reference conditioning") }
        return ImportedVoiceArtifact(data: data, voice: voice, isPack: true)
    }

    /// Create a durable QUICK recipe from this take. Consent is supplied by the
    /// caller's captured confirmation; an imported .spk never enters this path.
    func enrollQuick(pcm samples: [Float], consentAttested: Bool) throws -> ImportedVoiceArtifact {
        guard !Task.isCancelled else { throw EngineError.cancelled }
        guard consentAttested else { throw EngineError.native("confirm permission to clone this voice") }
        guard (385...1_440_000).contains(samples.count), samples.allSatisfy(\.isFinite) else {
            throw EngineError.native("Quick enrollment needs finite mono 24 kHz audio of up to 60 seconds")
        }
        guard let handle else { throw EngineError.native("engine not loaded") }
        let token = try NativeCancellation()
        try cancellationController.begin(token)
        defer { cancellationController.end(token) }
        var native: OpaquePointer?
        var bytes: UnsafeMutablePointer<UInt8>?
        var count = 0
        let status = samples.withUnsafeBufferPointer { input in
            ftts_enroll_quick_voice(
                handle, input.baseAddress, input.count, consentAttested ? 1 : 0,
                token.handle, &native, &bytes, &count)
        }
        defer {
            if let native { ftts_voice_close(native) }
            if let bytes { ftts_voice_bytes_free(bytes, count) }
        }
        if status == FTTS_SYNTH_CANCELLED || Task.isCancelled { throw EngineError.cancelled }
        guard status == 0, native != nil, let bytes, (1...(64 * 1_024 * 1_024)).contains(count) else {
            throw EngineError.lastFromNative()
        }
        let data = Data(bytes: bytes, count: count)
        let voice = try PackedVoice(data: data)
        guard !voice.usesReference else { throw EngineError.native("Quick enrollment returned reference conditioning") }
        try Task.checkCancellation()
        return ImportedVoiceArtifact(data: data, voice: voice, isPack: true)
    }

    func enroll(pcm samples: [Float]) throws -> [Float] {
        guard !Task.isCancelled else { throw EngineError.cancelled }
        guard let handle else { throw EngineError.native("engine not loaded") }
        let token = try NativeCancellation()
        try cancellationController.begin(token)
        defer { cancellationController.end(token) }
        var out = [Float](repeating: 0, count: Self.speakerWidth)
        let code = samples.withUnsafeBufferPointer { input in
            out.withUnsafeMutableBufferPointer { output in
                ftts_enroll_with_cancellation(
                    handle, input.baseAddress, input.count, output.baseAddress, token.handle)
            }
        }
        if code == FTTS_SYNTH_CANCELLED || Task.isCancelled { throw EngineError.cancelled }
        guard code == 0 else { throw EngineError.lastFromNative() }
        return out
    }

    deinit {
        if let handle {
            ftts_engine_close(handle)
        }
    }
}

/// Conservative, deterministic speech mastering for synthesized 24 kHz mono
/// audio. It corrects recording-dependent tonal extremes, normalizes active
/// speech rather than leading/trailing silence, and catches peaks without
/// changing the timing or sample count used by playback and exports.
enum SpeechMastering {
    private static let targetActiveRMS: Float = 0.112 // approximately -19 dBFS
    private static let limiterKnee: Float = 0.82
    private static let limiterCeiling: Float = 0.95

    static func process(
        _ input: [Float],
        sampleRate: Float = 24_000,
        maximumGain: Float = 24.0
    ) -> [Float] {
        guard input.count > 1, sampleRate > 0 else { return input }

        var peak: Float = 0
        for sample in input where sample.isFinite {
            peak = max(peak, abs(sample))
        }
        guard peak > 0.001 else { return input.map { $0.isFinite ? $0 : 0 } }

        // DC/rumble removal. The one-pole high-pass is intentionally below the
        // useful speech fundamental, so it removes recording bias without
        // thinning ordinary voices.
        let highPassPole = exp(-2 * Float.pi * 70 / sampleRate)
        var cleaned = [Float](repeating: 0, count: input.count)
        var previousInput: Float = 0
        var previousOutput: Float = 0
        for index in input.indices {
            let sample = input[index].isFinite ? input[index] : 0
            let output = sample - previousInput + highPassPole * previousOutput
            cleaned[index] = output
            previousInput = sample
            previousOutput = output
        }

        // Split into reconstructing low/mid/high bands. Analysis determines a
        // gentle, bounded correction; no band moves more than 2.5 dB, so this
        // reduces microphone coloration without replacing the voice's timbre.
        let lowCoefficient = onePoleCoefficient(cutoff: 220, sampleRate: sampleRate)
        let presenceCoefficient = onePoleCoefficient(cutoff: 3_400, sampleRate: sampleRate)
        var lowState: Float = 0
        var presenceState: Float = 0
        var lowEnergy: Double = 0
        var midEnergy: Double = 0
        var highEnergy: Double = 0
        let analysisGate = max(0.003, peak * 0.012)

        for index in cleaned.indices {
            let sample = cleaned[index]
            lowState += lowCoefficient * (sample - lowState)
            presenceState += presenceCoefficient * (sample - presenceState)
            let low = lowState
            let high = sample - presenceState
            let mid = presenceState - low
            if abs(sample) >= analysisGate {
                lowEnergy += Double(low * low)
                midEnergy += Double(mid * mid)
                highEnergy += Double(high * high)
            }
        }

        let totalEnergy = lowEnergy + midEnergy + highEnergy
        let lowShare = totalEnergy > 0 ? Float(lowEnergy / totalEnergy) : 0.22
        let highShare = totalEnergy > 0 ? Float(highEnergy / totalEnergy) : 0.12
        let lowGain = decibelsToGain(clamp((0.22 - lowShare) * 10, -2.5, 2.0))
        let highGain = decibelsToGain(clamp((0.12 - highShare) * 12, -2.5, 2.0))

        var equalized = [Float](repeating: 0, count: cleaned.count)
        lowState = 0
        presenceState = 0
        for index in equalized.indices {
            let sample = cleaned[index]
            lowState += lowCoefficient * (sample - lowState)
            presenceState += presenceCoefficient * (sample - presenceState)
            let low = lowState
            let high = sample - presenceState
            let mid = presenceState - low
            equalized[index] = low * lowGain + mid + high * highGain
        }

        let activeRMS = gatedRMS(equalized, sampleRate: sampleRate)
        guard activeRMS > 0.000_1 else { return equalized }
        let loudnessGain = clamp(targetActiveRMS / activeRMS, 0.25, max(0.25, maximumGain))

        for index in equalized.indices {
            equalized[index] = softLimit(equalized[index] * loudnessGain)
        }
        let fadeSamples = min(equalized.count / 2, max(1, Int(sampleRate * 0.004)))
        if fadeSamples > 1 {
            for index in 0..<fadeSamples {
                let gain = Float(index) / Float(fadeSamples - 1)
                equalized[index] *= gain
                equalized[equalized.count - 1 - index] *= gain
            }
        }
        return equalized
    }

    private static func gatedRMS(_ samples: [Float], sampleRate: Float) -> Float {
        let window = max(1, Int(sampleRate * 0.020))
        var windowPowers: [Double] = []
        windowPowers.reserveCapacity((samples.count + window - 1) / window)
        var index = 0
        while index < samples.count {
            let end = min(samples.count, index + window)
            var power: Double = 0
            for sample in samples[index..<end] { power += Double(sample * sample) }
            windowPowers.append(power / Double(end - index))
            index = end
        }
        guard let maximum = windowPowers.max(), maximum > 0 else { return 0 }
        let gate = max(0.000_01, maximum * 0.01) // -50 dBFS or 20 dB below this clip's peak window
        let active = windowPowers.filter { $0 >= gate }
        guard !active.isEmpty else { return 0 }
        return Float(sqrt(active.reduce(0, +) / Double(active.count)))
    }

    private static func onePoleCoefficient(cutoff: Float, sampleRate: Float) -> Float {
        1 - exp(-2 * Float.pi * cutoff / sampleRate)
    }

    private static func decibelsToGain(_ decibels: Float) -> Float {
        pow(10, decibels / 20)
    }

    private static func softLimit(_ sample: Float) -> Float {
        let magnitude = abs(sample)
        guard magnitude > limiterKnee else { return sample }
        let span = limiterCeiling - limiterKnee
        let limited = limiterKnee + span * (1 - exp(-(magnitude - limiterKnee) / span))
        return sample.sign == .minus ? -limited : limited
    }

    private static func clamp(_ value: Float, _ lower: Float, _ upper: Float) -> Float {
        min(upper, max(lower, value))
    }
}
