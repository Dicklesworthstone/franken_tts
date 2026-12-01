import XCTest
@testable import FrankenTTS

@MainActor
final class VoiceLibraryTests: XCTestCase {
    func testSuggestedEnrollmentNameSkipsExistingNamesCaseInsensitively() {
        let library = VoiceLibrary()
        library.installDebugVoices([
            fixture(name: "My Voice"),
            fixture(name: "my voice 2"),
            fixture(name: "Workshop Narrator"),
        ])

        XCTAssertEqual(library.suggestedEnrollmentName(), "My Voice 3")
        XCTAssertEqual(
            library.suggestedEnrollmentName(base: "Workshop Narrator"),
            "Workshop Narrator 2"
        )
        XCTAssertEqual(library.suggestedEnrollmentName(base: "   "), "My Voice 3")
    }

    func testExistingVectorOnlyVoicesDecodeWithoutAStoredPack() throws {
        let original = fixture(name: "Existing voice")
        let data = try JSONSerialization.data(withJSONObject: [
            "id": original.id.uuidString, "name": original.name, "vector": original.vector,
        ])
        let decoded = try JSONDecoder().decode(EnrolledVoice.self, from: data)
        XCTAssertEqual(decoded, original)
        XCTAssertNil(decoded.pack)
    }

    func testRenamingAndReopeningPreservePackBytesAndReplacementDropsThePack() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var original = fixture(name: "Quality voice")
        original.pack = SavedVoicePack(usesReference: true)
        let metadataURL = directory.appendingPathComponent("\(original.id.uuidString).json")
        let packURL = directory.appendingPathComponent("\(original.id.uuidString).ftvoice")
        let bytes = Data("retained reference fixture".utf8)
        try bytes.write(to: packURL)
        try JSONEncoder().encode(original).write(to: metadataURL)
        let library = VoiceLibrary(directory: directory)
        try library.rename(id: original.id, to: "Renamed")
        let reopened = VoiceLibrary(directory: directory)
        XCTAssertEqual(reopened.voice(id: original.id)?.name, "Renamed")
        XCTAssertEqual(reopened.voice(id: original.id)?.pack, original.pack)
        XCTAssertEqual(try Data(contentsOf: packURL), bytes)
        // Invalid source data must raise an error, even when the metadata is valid.
        XCTAssertThrowsError(try reopened.packedVoice(id: original.id))
        try reopened.update(id: original.id, name: "New recording", vector: original.vector)
        XCTAssertNil(reopened.voice(id: original.id)?.pack)
        XCTAssertFalse(FileManager.default.fileExists(atPath: packURL.path))
    }

    func testNativeSpeakerArtifactImportsThroughTheSameSavedVoicePath() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var vector = [Float](repeating: 0, count: Engine.speakerWidth)
        vector[0] = 1
        var bytes = Data()
        for value in vector {
            var bits = value.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { bytes.append(contentsOf: $0) }
        }
        let source = directory.appendingPathComponent("Reference.spk")
        try bytes.write(to: source)
        let artifact = try ImportedVoiceArtifact.read(from: source)
        XCTAssertFalse(artifact.isPack)
        XCTAssertFalse(artifact.voice.usesReference)
        XCTAssertEqual(artifact.voice.vector, vector)
        let damagedPack = directory.appendingPathComponent("Damaged.ftvoice")
        try bytes.write(to: damagedPack)
        XCTAssertThrowsError(try ImportedVoiceArtifact.read(from: damagedPack))
        let library = VoiceLibrary(directory: directory)
        let voice = try library.add(name: "Imported speaker", artifact: artifact)
        XCTAssertEqual(VoiceLibrary(directory: directory).voice(id: voice.id), voice)
        XCTAssertNil(try library.packedVoice(id: voice.id))
        library.delete(id: voice.id)
        XCTAssertNil(library.voice(id: voice.id))
    }

    private func fixture(name: String) -> EnrolledVoice {
        EnrolledVoice(
            id: UUID(),
            name: name,
            vector: Array(repeating: 0, count: Engine.speakerWidth)
        )
    }
}
