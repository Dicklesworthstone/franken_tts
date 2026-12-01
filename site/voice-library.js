import { encodeSpeakerVector, MAX_VOICE_FILE_BYTES } from "./voices.js?v=@SITEV@";

export const MAX_SAVED_VOICES = 64;
export const MAX_SAVED_VOICE_BYTES = 64 * 1024 * 1024;
const DATABASE_NAME = "franken-tts-saved-voices";
const STATE_KEY = "library";

function voiceName(value) {
  if (typeof value !== "string") throw new Error("Give the voice a name.");
  const name = value.trim();
  if (!name || [...name].length > 40 || /[\u0000-\u001f\u007f]/u.test(name)) {
    throw new Error("Use a voice name of 1–40 characters without control characters.");
  }
  return name;
}

const nameKey = (name) => name.normalize("NFKC").toLowerCase();
const copyVoice = (voice) => ({
  ...voice, vector: new Float32Array(voice.vector), pack: voice.pack?.slice() ?? null,
});

function checkedRecipe(pack = null, usesReference = false) {
  if (typeof usesReference !== "boolean" || (usesReference && pack === null)
      || (pack !== null && (!(pack instanceof Uint8Array) || pack.byteLength === 0
        || pack.byteLength > MAX_VOICE_FILE_BYTES))) {
    throw new Error("Invalid saved voice recipe.");
  }
  return { pack, usesReference };
}

const equalBytes = (a, b) => a === b || (a !== null && b !== null &&
  a.byteLength === b.byteLength && a.every((value, index) => value === b[index]));

function checkedState(raw) {
  if (raw === undefined) return { version: 2, voices: [], selectedId: null };
  try {
    if (![1, 2].includes(raw.version) || !Array.isArray(raw.voices) || raw.voices.length > MAX_SAVED_VOICES) {
      throw new Error("invalid library schema");
    }
    const ids = new Set();
    const names = new Set();
    let recipeBytes = 0;
    const voices = raw.voices.map((voice) => {
      if (!voice || typeof voice.id !== "string" || !/^[\w-]{1,80}$/u.test(voice.id)
          || ids.has(voice.id) || !Number.isSafeInteger(voice.createdAt) || voice.createdAt < 0) {
        throw new Error("invalid saved voice");
      }
      const name = voiceName(voice.name);
      if (names.has(nameKey(name))) throw new Error("duplicate saved voice name");
      encodeSpeakerVector(voice.vector); // Validate dimensions and finite values on every read.
      if (raw.version === 2 && (typeof voice.usesReference !== "boolean" || voice.pack === undefined)) {
        throw new Error("missing saved voice recipe metadata");
      }
      const { pack, usesReference } = checkedRecipe(voice.pack, voice.usesReference);
      recipeBytes += pack?.byteLength ?? 0;
      if (recipeBytes > MAX_SAVED_VOICE_BYTES) throw new Error("saved recipes exceed the library limit");
      ids.add(voice.id);
      names.add(nameKey(name));
      return { id: voice.id, name, vector: new Float32Array(voice.vector), pack, usesReference, createdAt: voice.createdAt };
    });
    if (raw.selectedId !== null && !ids.has(raw.selectedId)) throw new Error("invalid selection");
    // Older pages refuse version 2 rather than erasing recipe fields on their next save.
    return { version: 2, voices, selectedId: raw.selectedId };
  } catch {
    // Never overwrite a damaged library just because a new voice was enrolled.
    throw new Error("The saved voice library is damaged or uses an unsupported version. Export your current voice to keep it.");
  }
}

function snapshot(state) {
  return {
    voices: state.voices.map(copyVoice).sort((a, b) => a.name.localeCompare(b.name)),
    selectedId: state.selectedId,
  };
}

/// One IndexedDB transaction owns each complete read/modify/write. Separate tabs cannot
/// lose each other's saved voices, and quota or transaction failures leave the old state intact.
export function indexedVoiceStorage(indexedDB = globalThis.indexedDB) {
  let opening;
  function open() {
    if (!indexedDB) return Promise.reject(new Error("This browser cannot save voices locally. Export your voice instead."));
    opening ??= new Promise((resolve, reject) => {
      let abandoned = false;
      const request = indexedDB.open(DATABASE_NAME, 1);
      request.onupgradeneeded = () => request.result.createObjectStore("voices");
      request.onerror = () => reject(request.error ?? new Error("Cannot open the saved voice library."));
      request.onblocked = () => {
        abandoned = true;
        reject(new Error("Close another FrankenTTS tab to open the saved voice library."));
      };
      request.onsuccess = () => {
        const database = request.result;
        if (abandoned) { database.close(); return; }
        database.onversionchange = () => { database.close(); opening = undefined; };
        resolve(database);
      };
    }).catch((error) => { opening = undefined; throw error; });
    return opening;
  }
  return {
    async transact(change) {
      const database = await open();
      return new Promise((resolve, reject) => {
        let result;
        let failure;
        const transaction = database.transaction("voices", change ? "readwrite" : "readonly");
        const records = transaction.objectStore("voices");
        const request = records.get(STATE_KEY);
        transaction.oncomplete = () => resolve(result);
        transaction.onabort = () => reject(failure ?? transaction.error ?? new Error("The saved voice change was not completed."));
        transaction.onerror = () => {}; // onabort owns the verdict; success waits for commit.
        request.onsuccess = () => {
          try {
            const state = request.result === undefined
              ? { version: 1, voices: [], selectedId: null } : request.result;
            result = change ? change(state) : state;
            if (change) records.put(state, STATE_KEY);
          } catch (error) {
            failure = error;
            transaction.abort();
          }
        };
      });
    },
  };
}

export function createVoiceLibrary({
  storage = indexedVoiceStorage(),
  makeId = () => crypto.randomUUID(),
  now = () => Date.now(),
} = {}) {
  // The storage transaction mutates its own state. Copy the validated result back only
  // after a successful operation; caller-owned vectors never become stored references.
  const update = (change) => storage.transact((raw) => {
    const state = checkedState(raw);
    const value = change(state);
    Object.assign(raw, state);
    return value;
  });
  return {
    list: async () => snapshot(checkedState(await storage.transact())),
    save(name, vector, { pack = null, usesReference = false } = {}) {
      const cleanName = voiceName(name);
      encodeSpeakerVector(vector);
      checkedRecipe(pack, usesReference);
      const copied = new Float32Array(vector);
      const copiedPack = pack?.slice() ?? null;
      return update((state) => {
        const existing = state.voices.find((voice) =>
          equalBytes(voice.pack, copiedPack) && voice.usesReference === usesReference &&
          voice.vector.every((value, index) => value === copied[index]));
        if (existing) {
          state.selectedId = existing.id;
          return { ...snapshot(state), voice: copyVoice(existing), created: false };
        }
        if (state.voices.some((voice) => nameKey(voice.name) === nameKey(cleanName))) {
          throw new Error("A saved voice already has that name. Choose another name.");
        }
        if (state.voices.length >= MAX_SAVED_VOICES) {
          throw new Error(`This browser already has ${MAX_SAVED_VOICES} saved voices. Export and delete one before saving another.`);
        }
        const recipeBytes = state.voices.reduce((total, voice) => total + (voice.pack?.byteLength ?? 0), 0);
        if (recipeBytes + (copiedPack?.byteLength ?? 0) > MAX_SAVED_VOICE_BYTES) {
          throw new Error("Saved voice packs exceed 64 MiB. Export and delete a saved pack before adding another.");
        }
        const voice = { id: makeId(), name: cleanName, vector: copied, pack: copiedPack, usesReference, createdAt: now() };
        if (state.voices.some((entry) => entry.id === voice.id)) throw new Error("Cannot allocate a new voice identity. Try again.");
        state.voices.push(voice);
        state.selectedId = voice.id;
        checkedState(state);
        return { ...snapshot(state), voice: copyVoice(voice), created: true };
      });
    },
    select(id) {
      return update((state) => {
        const voice = id === null ? null : state.voices.find((entry) => entry.id === id);
        if (id !== null && !voice) throw new Error("That saved voice was removed in another tab. Choose a different voice.");
        state.selectedId = id;
        return { ...snapshot(state), voice: voice ? copyVoice(voice) : null };
      });
    },
    rename(id, name) {
      const cleanName = voiceName(name);
      return update((state) => {
        const voice = state.voices.find((entry) => entry.id === id);
        if (!voice) throw new Error("That saved voice no longer exists.");
        if (state.voices.some((entry) => entry.id !== id && nameKey(entry.name) === nameKey(cleanName))) {
          throw new Error("A saved voice already has that name. Choose another name.");
        }
        voice.name = cleanName;
        return { ...snapshot(state), voice: copyVoice(voice) };
      });
    },
    remove(id) {
      return update((state) => {
        state.voices = state.voices.filter((voice) => voice.id !== id);
        if (state.selectedId === id) state.selectedId = null;
        return snapshot(state);
      });
    },
  };
}
