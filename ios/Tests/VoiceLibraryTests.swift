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

    func testVoiceLabContinuesPastUnreadablePacksWithoutUsingTheirStoredVectors() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let vector = fixture(name: "Preset").vector
        func candidate(_ name: String, packID: UUID? = nil, reference: Bool = false)
            -> VoiceComparisonCandidate
        {
            VoiceComparisonCandidate(
                id: name, selectionID: name, name: name, character: "", speaker: vector,
                personal: packID != nil, voicePackID: packID, usesReference: reference)
        }
        var quick = fixture(name: "Unreadable quick pack")
        quick.pack = SavedVoicePack(usesReference: false)
        var reference = fixture(name: "Missing reference pack")
        reference.pack = SavedVoicePack(usesReference: true)
        for voice in [quick, reference] {
            try JSONEncoder().encode(voice).write(
                to: directory.appendingPathComponent("\(voice.id.uuidString).json"))
        }
        try Data("broken".utf8).write(
            to: directory.appendingPathComponent("\(quick.id.uuidString).ftvoice"))
        let voices = [
            candidate("First"), candidate("Broken", packID: quick.id), candidate("Second"),
            candidate("Missing", packID: reference.id, reference: true), candidate("Third"),
        ]
        var groups = [[Int]]()
        var failures = [Int]()
        try await VoiceComparisonCandidate.render(
            voices, library: VoiceLibrary(directory: directory),
            failed: { index, _ in failures.append(index) }
        ) { indices, inputs in
            groups.append(indices)
            XCTAssertEqual(inputs.count, indices.count)
            XCTAssertTrue(inputs.allSatisfy { $0.voicePack == nil && $0.speaker == vector })
        }
        XCTAssertEqual(groups, [[0, 2], [4]])
        XCTAssertEqual(failures, [1, 3])
    }

    func testStoppingVoiceLabBetweenGroupsDoesNotStartAnotherVoice() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let library = VoiceLibrary(directory: directory)
        let vector = fixture(name: "Preset").vector
        let first = VoiceComparisonCandidate(
            id: "first", selectionID: "first", name: "First", character: "", speaker: vector,
            personal: false)
        let next = VoiceComparisonCandidate(
            id: "next", selectionID: "next", name: "Next", character: "", speaker: vector,
            personal: true, voicePackID: UUID(), usesReference: true)
        let task = Task { @MainActor in
            do {
                try await VoiceComparisonCandidate.render(
                    [first, next], library: library,
                    failed: { _, _ in XCTFail("opened the next pack after Stop") }
                ) { indices, _ in
                    XCTAssertEqual(indices, [0])
                    withUnsafeCurrentTask { $0?.cancel() }
                }
                XCTFail("expected cancellation")
            } catch is CancellationError {
                // The next reference was never opened or sent to the engine.
            } catch {
                XCTFail("unexpected failure: \(error)")
            }
        }
        await task.value
    }

    private func fixture(name: String) -> EnrolledVoice {
        EnrolledVoice(
            id: UUID(),
            name: name,
            vector: Array(repeating: 0, count: Engine.speakerWidth)
        )
    }
}
