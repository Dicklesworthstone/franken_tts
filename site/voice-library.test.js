import test from "node:test";
import assert from "node:assert/strict";
import { createVoiceLibrary, indexedVoiceStorage, MAX_SAVED_VOICES } from "./voice-library.js";

function fixture() {
  let state = { version: 1, voices: [], selectedId: null };
  let failWrites = false;
  let next = 0;
  const storage = {
    async transact(change) {
      const staged = structuredClone(state);
      if (!change) return staged;
      const result = change(staged);
      if (failWrites) throw new DOMException("Storage is full", "QuotaExceededError");
      state = structuredClone(staged);
      return result;
    },
  };
  return {
    library: createVoiceLibrary({ storage, makeId: () => `voice-${++next}`, now: () => 123 }),
    reopen: () => createVoiceLibrary({ storage }),
    set: (value) => { state = value; },
    raw: () => structuredClone(state),
    fail: () => { failWrites = true; },
  };
}

function vector(value = 0.25) {
  return new Float32Array(1024).fill(value);
}

test("saving explicitly persists exact vectors and the selected identity across reopen", async () => {
  const f = fixture();
  assert.deepEqual(await f.library.list(), { voices: [], selectedId: null });
  const source = vector();
  const saved = await f.library.save("  My voice  ", source);
  assert.equal(saved.created, true);
  assert.equal(saved.voice.name, "My voice");
  source.fill(1);
  saved.voice.vector.fill(2);
  const loaded = await f.reopen().list();
  assert.equal(loaded.selectedId, "voice-1");
  assert.deepEqual(loaded.voices[0].vector, vector());
  loaded.voices[0].vector.fill(3);
  assert.deepEqual((await f.library.list()).voices[0].vector, vector());
});

test("saving the same speaker twice selects its existing identity without replacing its name", async () => {
  const f = fixture();
  const first = await f.library.save("Narrator", vector());
  await f.library.select(null);
  const second = await f.library.save("Another label", vector());
  assert.equal(second.created, false);
  assert.equal(second.voice.id, first.voice.id);
  assert.equal(second.voice.name, "Narrator");
  assert.equal(second.voices.length, 1);
  assert.equal((await f.reopen().list()).selectedId, first.voice.id);
});

test("names are explicit, bounded, and unique across case and Unicode compatibility forms", async () => {
  const f = fixture();
  for (const name of ["", "   ", "a\nvoice", "a\0voice", "😀".repeat(41)]) {
    assert.throws(() => f.library.save(name, vector()), /name/);
  }
  await f.library.save("Narrator", vector());
  await assert.rejects(f.library.save("ＮＡＲＲＡＴＯＲ", vector(0.5)), /already has/);
  const other = await f.library.save("Other", vector(0.75));
  await assert.rejects(f.library.rename(other.voice.id, "NARRATOR"), /already has/);
  const renamed = await f.library.rename(other.voice.id, "Élodie");
  assert.equal(renamed.voice.name, "Élodie");
  assert.equal((await f.reopen().list()).voices.find((v) => v.id === other.voice.id).name, "Élodie");
});

test("delete clears only that voice and clears a deleted selection", async () => {
  const f = fixture();
  const first = await f.library.save("First", vector());
  const second = await f.library.save("Second", vector(0.5));
  await f.library.remove(first.voice.id);
  assert.equal((await f.library.list()).selectedId, second.voice.id);
  await f.library.remove(second.voice.id);
  assert.deepEqual(await f.reopen().list(), { voices: [], selectedId: null });
  await assert.rejects(f.library.select(second.voice.id), /removed/);
  await assert.rejects(f.library.rename(second.voice.id, "Missing"), /no longer exists/);
});

test("selecting a preset can clear saved selection without erasing voices", async () => {
  const f = fixture();
  await f.library.save("My voice", vector());
  await f.library.select(null);
  const reopened = await f.reopen().list();
  assert.equal(reopened.selectedId, null);
  assert.equal(reopened.voices.length, 1);
});

test("quota failure cannot publish a partial save, rename, selection, or deletion", async () => {
  const f = fixture();
  const saved = await f.library.save("Saved", vector());
  const before = f.raw();
  f.fail();
  for (const operation of [
    () => f.library.save("New", vector(0.5)),
    () => f.library.rename(saved.voice.id, "Changed"),
    () => f.library.select(null),
    () => f.library.remove(saved.voice.id),
  ]) {
    await assert.rejects(operation(), { name: "QuotaExceededError" });
    assert.deepEqual(f.raw(), before);
  }
});

test("damaged records and future schemas are refused without overwriting storage", async () => {
  const f = fixture();
  await f.library.save("Saved", vector());
  const good = f.raw();
  const corruptions = [
    (s) => { s.version = 3; },
    (s) => { s.voices[0].vector = vector().subarray(1); },
    (s) => { s.voices[0].vector[4] = NaN; },
    (s) => { s.voices[0].name = ""; },
    (s) => { s.voices[0].createdAt = Infinity; },
    (s) => { s.voices[0].pack = new ArrayBuffer(8); },
    (s) => { s.voices[0].pack = new Uint8Array(); },
    (s) => { s.voices[0].usesReference = true; },
    (s) => { delete s.voices[0].usesReference; },
    (s) => { delete s.voices[0].pack; },
    (s) => { s.selectedId = "missing"; },
    (s) => { s.voices.push(s.voices[0]); },
  ];
  for (const corrupt of corruptions) {
    const bad = structuredClone(good);
    corrupt(bad);
    f.set(bad);
    await assert.rejects(f.library.list(), /damaged/);
    await assert.rejects(f.library.save("New", vector(0.5)), /damaged/);
    assert.deepEqual(f.raw(), bad);
  }
});

test("bounded storage refuses excess voices and permits saving after explicit deletion", async () => {
  const f = fixture();
  for (let i = 0; i < MAX_SAVED_VOICES; i++) await f.library.save(`Voice ${i}`, vector(i));
  await assert.rejects(f.library.save("One too many", vector(100)), /64 saved voices/);
  await f.library.remove("voice-1");
  assert.equal((await f.library.save("Replacement", vector(100))).voices.length, MAX_SAVED_VOICES);
});

test("invalid vectors never reach persistence and unavailable browser storage is actionable", async () => {
  const f = fixture();
  for (const invalid of [new Float32Array(10), Array(1024).fill(0), vector(NaN), vector(Infinity)]) {
    assert.throws(() => f.library.save("Invalid", invalid));
  }
  assert.equal((await f.library.list()).voices.length, 0);
  await assert.rejects(indexedVoiceStorage(null).transact(), /Export your voice/);
});

test("quality voice recipes survive save, restore, rename and export without sharing mutable buffers", async () => {
  const f = fixture();
  const pack = Uint8Array.of(1, 2, 3, 4);
  const original = pack.slice();
  const saved = await f.library.save("Quality", vector(), { pack, usesReference: true });
  pack.fill(0);
  saved.voice.pack.fill(9);
  saved.voices[0].pack.fill(8);
  const reopened = await f.reopen().list();
  assert.equal(reopened.selectedId, saved.voice.id);
  assert.equal(reopened.voices[0].usesReference, true);
  assert.deepEqual(reopened.voices[0].pack, original);
  const renamed = await f.library.rename(saved.voice.id, "Quality renamed");
  assert.deepEqual(renamed.voice.pack, original);
  assert.equal(renamed.voice.usesReference, true);
  assert.equal(f.raw().version, 2, "old pages must refuse the recipe-bearing schema");
});

test("the same embedding with different reference conditioning remains a distinct voice", async () => {
  const f = fixture();
  await f.library.save("Quick", vector());
  const first = await f.library.save("First reference", vector(), { pack: Uint8Array.of(1), usesReference: true });
  const second = await f.library.save("Second reference", vector(), { pack: Uint8Array.of(2), usesReference: true });
  assert.notEqual(first.voice.id, second.voice.id);
  const repeated = await f.library.save("Same file", vector(), { pack: Uint8Array.of(1), usesReference: true });
  assert.equal(repeated.created, false);
  assert.equal(repeated.voice.id, first.voice.id);
  assert.equal(repeated.voices.length, 3);
});

test("version-one vector libraries migrate on a successful transaction and preserve selection", async () => {
  const f = fixture();
  f.set({ version: 1, voices: [{ id: "old", name: "Old voice", vector: vector(), createdAt: 1 }], selectedId: "old" });
  const loaded = await f.library.list();
  assert.equal(loaded.selectedId, "old");
  assert.equal(loaded.voices[0].pack, null);
  assert.equal(loaded.voices[0].usesReference, false);
  assert.equal(f.raw().version, 1, "reading alone does not mutate storage");
  await f.library.rename("old", "Renamed");
  assert.equal(f.raw().version, 2);
  assert.equal((await f.reopen().list()).selectedId, "old");
});

test("failed recipe publication leaves the previous complete library untouched", async () => {
  const f = fixture();
  await f.library.save("First", vector(), { pack: Uint8Array.of(1), usesReference: true });
  const before = f.raw();
  f.fail();
  await assert.rejects(f.library.save("Second", vector(), { pack: Uint8Array.of(2), usesReference: true }), { name: "QuotaExceededError" });
  assert.deepEqual(f.raw(), before);
  assert.throws(() => f.library.save("Incomplete", vector(), { usesReference: true }), /Invalid/);
});
