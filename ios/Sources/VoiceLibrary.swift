// Persistent enrolled voices: one JSON file per voice under Application Support.
//
// Imported voice packs keep their exact portable bytes beside the small JSON metadata.
// The voice library is backed up with the app, independently of model downloads.

import Foundation
import FttsCore
import Observation

struct SavedVoicePack: Codable, Equatable, Sendable {
    let usesReference: Bool
    /// Older packs use the voice ID alone. Re-recordings publish a new file before the metadata swap.
    var generation: UUID? = nil
}

struct EnrolledVoice: Identifiable, Codable, Equatable, Sendable {
    let id: UUID
    var name: String
    var vector: [Float]
    var pack: SavedVoicePack? = nil
}

struct ImportedVoiceArtifact: Sendable {
    let data: Data
    let voice: PackedVoice
    let isPack: Bool

    static func read(from url: URL) throws -> ImportedVoiceArtifact {
        let maximumBytes = 64 * 1_024 * 1_024
        let input = try FileHandle(forReadingFrom: url)
        defer { try? input.close() }
        let data = try input.read(upToCount: maximumBytes + 1) ?? Data()
        guard data.count <= maximumBytes else {
            throw EngineError.native("voice file exceeds the 64 MiB import limit")
        }
        let isPack = data.starts(with: [0x46, 0x54, 0x56, 0x43, 0x45, 0, 0, 0])
        guard url.pathExtension.lowercased() != "ftvoice" || isPack else {
            throw EngineError.native("the voice pack header is damaged; import the original file again")
        }
        let voice = try PackedVoice(data: data)
        return ImportedVoiceArtifact(data: data, voice: voice, isPack: isPack)
    }
}

enum VoicePackExport: String, CaseIterable, Sendable {
    case privatePack = "Private"
    case minimal = "Minimal"
    case original = "Original"

    var description: String {
        switch self {
        case .privatePack:
            "Keeps voiceprints, enrollment metadata and any reference transcript and speech codes. Removes recordings from every reference."
        case .minimal:
            "Shares the voiceprints, consent and provenance. Removes transcripts, speech codes, recordings and signal diagnostics."
        case .original:
            "Shares the complete saved file, including any recordings, transcripts and enrollment metadata it contains."
        }
    }

    func data(from original: Data) throws -> Data {
        guard self != .original else { return original }
        let profile = self == .privatePack ? FTTS_VOICE_PROFILE_PRIVATE : FTTS_VOICE_PROFILE_MINIMAL
        var bytes: UnsafeMutablePointer<UInt8>?
        var length = 0
        let result = original.withUnsafeBytes { input in
            ftts_voice_export_profile(
                input.bindMemory(to: UInt8.self).baseAddress, input.count, Int32(profile), &bytes, &length)
        }
        guard result == 0, let bytes else { throw EngineError.lastFromNative() }
        return Data(bytesNoCopy: bytes, count: length, deallocator: .custom { pointer, count in
            ftts_voice_bytes_free(pointer.assumingMemoryBound(to: UInt8.self), count)
        })
    }
}

/// A small snapshot that can verify and open one saved pack away from the UI actor.
struct StoredVoiceArtifact: Sendable {
    let url: URL
    let vector: [Float]
    let usesReference: Bool

    func read() throws -> ImportedVoiceArtifact {
        let artifact = try ImportedVoiceArtifact.read(from: url)
        guard artifact.isPack, artifact.voice.vector == vector,
              artifact.voice.usesReference == usesReference else {
            throw EngineError.native("the saved voice pack no longer matches this voice; import it again")
        }
        return artifact
    }

    // A nonisolated async method keeps validation, conversion and file IO off the UI actor.
    func export(profile: VoicePackExport) async throws -> URL {
        try Task.checkCancellation()
        let original = try read().data
        try Task.checkCancellation()
        let bytes = try profile.data(from: original)
        try Task.checkCancellation()
        // Include the source generation and requested profile. An outstanding share sheet
        // must keep referring to exactly the artifact the user chose.
        let stem = url.deletingPathExtension().lastPathComponent
        let destination = FileManager.default.temporaryDirectory.appendingPathComponent(
            "FrankenTTS-\(stem)-\(profile.rawValue.lowercased()).ftvoice")
        try bytes.write(to: destination, options: .atomic)
        return destination
    }
}

@MainActor
@Observable
final class VoiceLibrary {
    private(set) var voices: [EnrolledVoice] = []

    private let directory: URL

    init(directory: URL? = nil) {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        self.directory = directory
            ?? base.appendingPathComponent("franken_tts/voices", isDirectory: true)
        reload()
    }

    #if DEBUG
        /// Non-persistent layout fixture for UI tests. Long names are especially
        /// important here because a wrapped label changes the height of an entire
        /// adaptive grid row on compact phones.
        func installDebugVoices(_ fixtures: [EnrolledVoice]) {
            voices = fixtures.sorted {
                $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending
            }
        }
    #endif

    func reload() {
        let contents =
            (try? FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: nil)) ?? []
        voices =
            contents
            .filter { $0.pathExtension == "json" }
            .compactMap { url in
                guard let data = try? Data(contentsOf: url),
                      let voice = try? JSONDecoder().decode(EnrolledVoice.self, from: data),
                      url.deletingPathExtension().lastPathComponent
                        .caseInsensitiveCompare(voice.id.uuidString) == .orderedSame
                else { return nil }
                return voice
            }
            // A truncated or hand-edited file must not reach the engine or the card
            // renderer; both require exactly the speaker width, all finite.
            .filter { voice in
                voice.vector.count == Engine.speakerWidth
                    && voice.vector.allSatisfy(\.isFinite)
                    && !voice.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    && !voice.name.utf8.contains(0)
            }
            .sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }

    func voice(id: UUID) -> EnrolledVoice? {
        voices.first { $0.id == id }
    }

    /// Return a friendly, unused label so a new enrollment can begin immediately.
    /// Voice names are presentation labels rather than storage keys, but avoiding
    /// duplicates makes the library and the synthesis picker unambiguous.
    func suggestedEnrollmentName(base: String = "My Voice") -> String {
        let trimmedBase = base.trimmingCharacters(in: .whitespacesAndNewlines)
        let root = trimmedBase.isEmpty ? "My Voice" : trimmedBase

        func isAvailable(_ candidate: String) -> Bool {
            !voices.contains { voice in
                voice.name.trimmingCharacters(in: .whitespacesAndNewlines)
                    .localizedCaseInsensitiveCompare(candidate) == .orderedSame
            }
        }

        if isAvailable(root) { return root }

        var suffix = 2
        while !isAvailable("\(root) \(suffix)") {
            suffix += 1
        }
        return "\(root) \(suffix)"
    }

    @discardableResult
    func add(name: String, vector: [Float]) throws -> EnrolledVoice {
        let voice = EnrolledVoice(id: UUID(), name: name, vector: vector)
        try persist(voice)
        reload()
        return voice
    }

    @discardableResult
    func add(name: String, artifact: ImportedVoiceArtifact) throws -> EnrolledVoice {
        if !artifact.isPack {
            return try add(name: name, vector: artifact.voice.vector)
        }
        return try savePack(name: name, artifact: artifact)
    }

    @discardableResult
    func savePack(
        name: String, artifact: ImportedVoiceArtifact, replacing id: UUID? = nil
    ) throws -> EnrolledVoice {
        guard artifact.isPack else { throw EngineError.native("a saved pack is required") }
        let old = id.flatMap { self.voice(id: $0) }
        guard id == nil || old != nil else { throw EngineError.native("that saved voice no longer exists") }
        var voice = EnrolledVoice(id: id ?? UUID(), name: name, vector: artifact.voice.vector)
        let pack = SavedVoicePack(
            usesReference: artifact.voice.usesReference, generation: old == nil ? nil : UUID())
        voice.pack = pack
        try validate(voice)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let destination = packURL(for: voice.id, pack: pack)
        try artifact.data.write(to: destination, options: .atomic)
        do {
            try persist(voice)
        } catch {
            try? FileManager.default.removeItem(at: destination)
            throw error
        }
        if let old, let previous = old.pack {
            try? FileManager.default.removeItem(at: packURL(for: old.id, pack: previous))
        }
        reload()
        return voice
    }

    func packedVoice(id: UUID) throws -> PackedVoice? {
        try storedArtifact(id: id)?.read().voice
    }

    func storedArtifact(id: UUID) throws -> StoredVoiceArtifact? {
        guard let voice = voice(id: id) else {
            throw EngineError.native("that saved voice no longer exists")
        }
        guard let pack = voice.pack else { return nil }
        return StoredVoiceArtifact(
            url: packURL(for: id, pack: pack), vector: voice.vector, usesReference: pack.usesReference)
    }

    func exportPack(id: UUID, profile: VoicePackExport) async throws -> URL {
        guard let artifact = try storedArtifact(id: id) else {
            throw EngineError.native("this voice has no saved voice pack")
        }
        return try await artifact.export(profile: profile)
    }

    func rename(id: UUID, to name: String) throws {
        guard var voice = voice(id: id) else {
            throw EngineError.native("that saved voice no longer exists")
        }
        voice.name = name
        try persist(voice)
        reload()
    }

    func replaceVector(id: UUID, with vector: [Float]) throws {
        guard let current = voice(id: id) else {
            throw EngineError.native("that saved voice no longer exists")
        }
        try update(id: id, name: current.name, vector: vector)
    }

    func update(id: UUID, name: String, vector: [Float]) throws {
        guard var voice = voice(id: id) else {
            throw EngineError.native("that saved voice no longer exists")
        }
        let previous = voice.pack
        voice.name = name
        voice.vector = vector
        voice.pack = nil
        try persist(voice)
        if let previous { try? FileManager.default.removeItem(at: packURL(for: id, pack: previous)) }
        reload()
    }

    func delete(id: UUID) {
        let previous = voice(id: id)?.pack
        if (try? FileManager.default.removeItem(at: url(for: id))) != nil, let previous {
            try? FileManager.default.removeItem(at: packURL(for: id, pack: previous))
        }
        reload()
    }

    private func packURL(for id: UUID, pack: SavedVoicePack) -> URL {
        let suffix = pack.generation.map { ".\($0.uuidString)" } ?? ""
        return directory.appendingPathComponent("\(id.uuidString)\(suffix).ftvoice")
    }

    private func url(for id: UUID) -> URL {
        directory.appendingPathComponent("\(id.uuidString).json")
    }

    private func validate(_ voice: EnrolledVoice) throws {
        guard voice.vector.count == Engine.speakerWidth,
              voice.vector.allSatisfy(\.isFinite)
        else {
            throw EngineError.native("voice fingerprint is damaged or has the wrong size")
        }
        guard !voice.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !voice.name.utf8.contains(0)
        else {
            throw EngineError.native("voice name must contain visible text without NUL characters")
        }
    }

    private func persist(_ voice: EnrolledVoice) throws {
        try validate(voice)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONEncoder().encode(voice).write(to: url(for: voice.id), options: .atomic)
    }
}
