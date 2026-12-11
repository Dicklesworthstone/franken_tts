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

    func testMixedComparisonRetainsReferenceIdentityAndOwnsQuickHandles() throws {
        let quality = try PackedVoice(data: Self.privateReferenceFixture())
        var vector = (0..<Engine.speakerWidth).map { Float($0 - 512) / 1024 }
        vector[0] = -Float.zero
        vector[1] = Float.leastNonzeroMagnitude
        let inputs = [
            MultiVoiceSynthesisInput(speaker: vector),
            MultiVoiceSynthesisInput(speaker: quality.vector, voicePack: quality),
            MultiVoiceSynthesisInput(speaker: quality.vector, voicePack: quality),
            MultiVoiceSynthesisInput(speaker: vector),
        ]
        let retained = try inputs.map { try $0.batchVoice() }
        XCTAssertFalse(retained[0].usesReference)
        XCTAssertFalse(retained[3].usesReference)
        XCTAssertTrue(retained[1] === quality)
        XCTAssertTrue(retained[2] === quality)
        XCTAssertTrue(retained[1].usesReference)
        XCTAssertFalse(retained[0] === retained[3])
        XCTAssertEqual(retained[0].vector.map(\.bitPattern), vector.map(\.bitPattern))
        XCTAssertEqual(retained[3].vector.map(\.bitPattern), vector.map(\.bitPattern))
        // Temporary source arrays are not needed after the native handle has copied them.
        vector[2] = 99
        XCTAssertNotEqual(retained[0].vector[2], vector[2])
    }

    func testComparisonQuickHandleRejectsMalformedVectorsWithoutSubstitutingAReference() {
        for vector in [
            [Float](repeating: 0, count: Engine.speakerWidth - 1),
            [Float](repeating: .nan, count: Engine.speakerWidth),
            [Float](repeating: .infinity, count: Engine.speakerWidth),
        ] {
            XCTAssertThrowsError(try MultiVoiceSynthesisInput(speaker: vector).batchVoice())
        }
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

    func testVoiceLabGroupsMixedReferencesWithinTheRequestedBoundAndKeepsFailureIndices() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appendingPathComponent("reference.ftvoice")
        try Self.privateReferenceFixture().write(to: source)
        let library = VoiceLibrary(directory: directory)
        let saved = try library.savePack(name: "Reference", artifact: ImportedVoiceArtifact.read(from: source))
        func candidate(_ index: Int, reference: Bool = false, missing: Bool = false) -> VoiceComparisonCandidate {
            VoiceComparisonCandidate(
                id: "voice-\(index)", selectionID: "voice-\(index)", name: "Voice \(index)",
                character: "", speaker: saved.vector, personal: reference,
                voicePackID: reference ? (missing ? UUID() : saved.id) : nil,
                usesReference: reference)
        }
        let candidates = [
            candidate(0), candidate(1, reference: true), candidate(2, reference: true, missing: true),
            candidate(3, reference: true), candidate(4), candidate(5), candidate(6), candidate(7),
        ]
        var groups = [[Int]]()
        var failures = [Int]()
        try await VoiceComparisonCandidate.render(
            candidates, library: library, batchSize: 3,
            failed: { index, _ in failures.append(index) }
        ) { indices, inputs in
            groups.append(indices)
            XCTAssertLessThanOrEqual(inputs.count, 3)
            XCTAssertEqual(inputs.count, indices.count)
            for (index, input) in zip(indices, inputs) {
                XCTAssertEqual(input.voicePack?.usesReference ?? false, candidates[index].usesReference)
            }
        }
        XCTAssertEqual(groups, [[0, 1], [3, 4, 5], [6, 7]])
        XCTAssertEqual(failures, [2])
        // A long vector-only run still prepares one shared native text plan.
        groups.removeAll()
        try await VoiceComparisonCandidate.render(
            (0..<5).map { candidate($0) }, library: library, batchSize: 3,
            failed: { _, error in XCTFail(error.localizedDescription) }
        ) { indices, _ in groups.append(indices) }
        XCTAssertEqual(groups, [[0, 1, 2, 3, 4]])
    }

    func testStoppingMixedVoiceLabAfterOneGroupDoesNotOpenTheNextReference() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let library = VoiceLibrary(directory: directory)
        let vector = fixture(name: "Preset").vector
        let candidates = [
            VoiceComparisonCandidate(id: "a", selectionID: "a", name: "A", character: "", speaker: vector, personal: false),
            VoiceComparisonCandidate(id: "b", selectionID: "b", name: "B", character: "", speaker: vector, personal: false),
            VoiceComparisonCandidate(id: "c", selectionID: "c", name: "C", character: "", speaker: vector,
                                     personal: true, voicePackID: UUID(), usesReference: true),
        ]
        let task = Task { @MainActor in
            do {
                try await VoiceComparisonCandidate.render(
                    candidates, library: library, batchSize: 2,
                    failed: { _, _ in XCTFail("opened the next reference after Stop") }
                ) { indices, _ in
                    XCTAssertEqual(indices, [0, 1])
                    withUnsafeCurrentTask { $0?.cancel() }
                }
                XCTFail("expected cancellation")
            } catch is CancellationError {
                // No conditioning for the next cohort was loaded.
            } catch {
                XCTFail("unexpected failure: \(error)")
            }
        }
        await task.value
    }

    func testSavedReferenceKeepsIdentityOnReopenReplacementAndExport() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let bytes = Self.privateReferenceFixture()
        let source = directory.appendingPathComponent("fixture.ftvoice")
        try bytes.write(to: source)
        let artifact = try ImportedVoiceArtifact.read(from: source)
        XCTAssertTrue(artifact.voice.usesReference)
        let library = VoiceLibrary(directory: directory)
        let first = try library.savePack(name: "First", artifact: artifact)
        let oldURL = try XCTUnwrap(library.storedArtifact(id: first.id)).url
        XCTAssertThrowsError(try library.savePack(name: "", artifact: artifact, replacing: first.id))
        XCTAssertEqual(try Data(contentsOf: oldURL), bytes)
        let replacement = try library.savePack(name: "Again", artifact: artifact, replacing: first.id)
        XCTAssertEqual(replacement.id, first.id)
        let reopened = VoiceLibrary(directory: directory)
        XCTAssertEqual(reopened.voice(id: first.id)?.name, "Again")
        XCTAssertTrue(try XCTUnwrap(reopened.packedVoice(id: first.id)).usesReference)
        XCTAssertFalse(FileManager.default.fileExists(atPath: oldURL.path))
        let exported = try await reopened.exportPack(id: first.id, profile: .original)
        defer { try? FileManager.default.removeItem(at: exported) }
        XCTAssertEqual(try Data(contentsOf: exported), bytes)
        let privateURL = try await reopened.exportPack(id: first.id, profile: .privatePack)
        let minimalURL = try await reopened.exportPack(id: first.id, profile: .minimal)
        defer {
            try? FileManager.default.removeItem(at: privateURL)
            try? FileManager.default.removeItem(at: minimalURL)
        }
        XCTAssertEqual(Set([exported, privateURL, minimalURL]).count, 3)
        let privateVoice = try ImportedVoiceArtifact.read(from: privateURL)
        let minimalVoice = try ImportedVoiceArtifact.read(from: minimalURL)
        XCTAssertTrue(privateVoice.voice.usesReference)
        XCTAssertFalse(minimalVoice.voice.usesReference)
        XCTAssertEqual(minimalVoice.voice.vector, privateVoice.voice.vector)
        XCTAssertEqual(try Data(contentsOf: exported), bytes)
        XCTAssertTrue(try XCTUnwrap(reopened.packedVoice(id: first.id)).usesReference)
        let candidate = VoiceComparisonCandidate(
            id: "reference", selectionID: "reference", name: "Again", character: "",
            speaker: replacement.vector, personal: true, voicePackID: first.id, usesReference: true)
        var dispatched = false
        try await VoiceComparisonCandidate.render(
            [candidate], library: reopened, failed: { _, error in XCTFail(error.localizedDescription) }
        ) { indices, inputs in
            dispatched = true
            XCTAssertEqual(indices, [0])
            XCTAssertEqual(inputs.first?.voicePack?.usesReference, true)
        }
        XCTAssertTrue(dispatched)
    }

    func testReferenceEnrollmentRefusesUnconfirmedTakeBeforeLoadingModel() {
        let model = LabModel()
        model.store.phase = .ready
        model.finishReferenceEnrollment(
            named: "Test", samples: Array(repeating: 0.1, count: 3 * WavWriter.sampleRate),
            transcript: "A short phrase for testing.", consentAttested: false)
        XCTAssertFalse(model.isEnrolling)
        XCTAssertFalse(model.enrollmentSaved)
        XCTAssertNotNil(model.lastError)
    }

    func testQuickEnrollmentRefusesUnconfirmedTakeWithoutReplacingTheSavedVoice() {
        let model = LabModel()
        model.store.phase = .ready
        let original = fixture(name: "Original voice")
        model.library.installDebugVoices([original])
        model.enrollmentTarget = original.id
        model.finishEnrollment(named: "Replacement", selectExcerpt: false, consentAttested: false)
        XCTAssertFalse(model.isEnrolling)
        XCTAssertFalse(model.enrollmentSaved)
        XCTAssertEqual(model.library.voice(id: original.id), original)
        XCTAssertEqual(model.enrollmentTarget, original.id)
        XCTAssertTrue(model.lastError?.contains("permission") == true)
    }

    func testQuickPrivatePackSurvivesReplacementReloadAndEveryExportProfile() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let minimal = try VoicePackExport.minimal.data(from: Self.privateReferenceFixture())
        let data = try VoicePackExport.privatePack.data(from: minimal)
        let artifact = ImportedVoiceArtifact(data: data, voice: try PackedVoice(data: data), isPack: true)
        XCTAssertFalse(artifact.voice.usesReference)
        let library = VoiceLibrary(directory: directory)
        let original = try library.add(name: "Legacy", vector: fixture(name: "Legacy").vector)
        let saved = try library.savePack(name: "Quick pack", artifact: artifact, replacing: original.id)
        XCTAssertEqual(saved.id, original.id)
        XCTAssertEqual(saved.pack?.usesReference, false)
        let reopened = VoiceLibrary(directory: directory)
        XCTAssertEqual(reopened.voice(id: saved.id), saved)
        let stored = try XCTUnwrap(reopened.storedArtifact(id: saved.id)).read()
        XCTAssertEqual(stored.data, data)
        XCTAssertFalse(stored.voice.usesReference)
        for profile in VoicePackExport.allCases {
            let url = try await reopened.exportPack(id: saved.id, profile: profile)
            defer { try? FileManager.default.removeItem(at: url) }
            let exported = try ImportedVoiceArtifact.read(from: url)
            XCTAssertTrue(exported.isPack)
            XCTAssertFalse(exported.voice.usesReference)
            XCTAssertEqual(exported.voice.vector, artifact.voice.vector)
            if profile == .original { XCTAssertEqual(exported.data, data) }
        }
        XCTAssertEqual(try XCTUnwrap(reopened.storedArtifact(id: saved.id)).read().data, data)
    }

    func testQuickEnrollmentStopBeforeTheTaskStartsDoesNotLoadOrSave() async throws {
        let model = LabModel()
        model.store.phase = .ready
        let original = fixture(name: "Original voice")
        model.library.installDebugVoices([original])
        model.enrollmentTarget = original.id
        model.finishEnrollment(named: "Replacement", selectExcerpt: true, consentAttested: true)
        XCTAssertTrue(model.isEnrolling)
        // This main-actor turn still owns execution, so no native work has begun.
        model.stopQuickEnrollment()
        let clock = ContinuousClock()
        let deadline = clock.now + .seconds(3)
        while model.isEnrolling && clock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(model.isEnrolling)
        XCTAssertFalse(model.enrollmentSaved)
        XCTAssertFalse(model.isEngineWarm)
        XCTAssertNil(model.lastError)
        XCTAssertEqual(model.library.voice(id: original.id), original)
        XCTAssertEqual(model.enrollmentTarget, original.id)
        let loaded = await model.engine.isLoaded
        XCTAssertFalse(loaded)
    }

    func testQuickEnrollmentCannotReplaceAnotherEngineOperation() {
        let model = LabModel()
        model.store.phase = .ready
        model.isComparingVoices = true
        model.finishEnrollment(named: "Busy", selectExcerpt: false, consentAttested: true)
        XCTAssertFalse(model.isEnrolling)
        XCTAssertFalse(model.enrollmentSaved)
        XCTAssertNil(model.lastError)
    }

    /// Native private v1 pack with one 16-code frame and a finite 1,024-wide
    /// vector. Both payloads are zero-filled and pinned by their SHA-256 digests.
    private static func privateReferenceFixture() -> Data {
        let directory = #"{"consent":{"attested":true,"method":"flag","statement_id":"frankentts-consent-v1"},"diagnostics":null,"language":null,"preprocessing":null,"profile":"private","provenance":{"engine":"fixture","source_frames":1920},"schema_version":1,"sections":[{"name":"speaker_embedding","length":4096,"offset":586,"sha256":"ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7"},{"name":"reference_codec_codes","length":64,"offset":4682,"sha256":"f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b"}],"speech_regions":[],"transcript":"Reference words."}"#
        var data = Data([0x46, 0x54, 0x56, 0x43, 0x45, 0, 0, 0, 1, 0, 0, 0])
        var length = UInt64(directory.utf8.count).littleEndian
        withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
        data.append(contentsOf: directory.utf8)
        data.append(Data(repeating: 0, count: 4096 + 64))
        return data
    }

    private func fixture(name: String) -> EnrolledVoice {
        EnrolledVoice(
            id: UUID(),
            name: name,
            vector: Array(repeating: 0, count: Engine.speakerWidth)
        )
    }
}
