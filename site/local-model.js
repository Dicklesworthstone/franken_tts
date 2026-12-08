// User-selected files stay in this session. Only the files the engine
// consumes are retained, even when the CLI model directory has other assets.
import { MODEL_FILES } from "./model-manifest.js?v=@SITEV@";
import { digestBlob } from "./sha256.js?v=@SITEV@";

export const CLI_CODEC = {
  bytes: 682293092,
  sha256: "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
};
const TEXT_KEYS = ["vocab", "merges", "tokenizerConfig"];
const HASH_SLICE = 4 * 1024 * 1024;

export function selectLocalModelFiles(files, manifest = MODEL_FILES, fullCodec = CLI_CODEC) {
  const pins = Object.fromEntries(manifest.map(pin => [pin.key, pin]));
  const paths = new Map(TEXT_KEYS.map(key => [pins[key].asset, key]));
  paths.set("speech_tokenizer/model.safetensors", "codec");
  paths.set(pins.codec.asset, "codec");
  const selected = {};
  let folder;
  for (const file of files) {
    const relative = file.webkitRelativePath || file.name;
    const slash = relative.indexOf("/");
    const root = slash < 0 ? "" : relative.slice(0, slash);
    if (folder !== undefined && root !== folder) throw new Error("Select one model folder at a time.");
    folder = root;
    const path = relative.slice(slash + 1);
    const key = paths.get(path) ?? (!path.includes("/") && /\.fttsq$/iu.test(path) ? "fttsq" : null);
    if (!key) continue;
    if (selected[key]) throw new Error(`Ambiguous model folder: more than one ${key === "fttsq" ? ".fttsq artifact" : key + " file"}.`);
    if (!Number.isSafeInteger(file.size) || file.size <= 0 || typeof file.slice !== "function") {
      throw new Error(`Invalid or empty local file: ${path}`);
    }
    selected[key] = file;
  }
  for (const key of ["fttsq", ...TEXT_KEYS]) {
    if (!selected[key]) throw new Error(`Missing ${key === "fttsq" ? "a top-level .fttsq artifact" : pins[key].asset} in the selected model folder.`);
  }
  const codecPin = selected.codec && [pins.codec, fullCodec].find(pin => pin.bytes === selected.codec.size);
  if (selected.codec && !codecPin) throw new Error("The codec size does not match the pinned CLI codec or the browser decoder prefix.");
  for (const key of TEXT_KEYS) {
    if (selected[key].size !== pins[key].bytes) throw new Error(`Unexpected size for ${selected[key].name}; use the pinned tokenizer files.`);
  }
  return { name: selected.fttsq.name, files: selected, pins: { ...pins, codec: codecPin ?? pins.codec } };
}

export async function readLocalModel(selection, signal, onProgress = () => {}) {
  const { files, pins } = selection;
  signal.throwIfAborted();
  const head = new Uint8Array(await files.fttsq.slice(0, 20).arrayBuffer());
  signal.throwIfAborted();
  const magic = [70, 84, 84, 83, 81, 0, 0, 0];
  if (head.length !== 20 || !magic.every((byte, index) => head[index] === byte)) throw new Error("Invalid .fttsq header.");
  const header = new DataView(head.buffer, head.byteOffset, head.byteLength);
  if (header.getUint32(8, true) !== 1) throw new Error("Unsupported .fttsq version; this engine requires version 1.");
  const directoryBytes = header.getBigUint64(12, true);
  if (!directoryBytes || directoryBytes > 64n * 1024n * 1024n || directoryBytes > BigInt(files.fttsq.size - 20)) {
    throw new Error("Invalid .fttsq directory length.");
  }
  const directoryData = await files.fttsq.slice(20, 20 + Number(directoryBytes)).arrayBuffer();
  signal.throwIfAborted();
  if (directoryData.byteLength !== Number(directoryBytes)) throw new Error("Short .fttsq directory read.");
  const directory = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(directoryData));
  // This only selects a source. The worker checks the full decoder inventory,
  // geometry, layout and section digests before retiring the previous engine.
  const embedded = Array.isArray(directory?.sections) && directory.sections.some(
    section => section?.access_class === "HOT_CODEC_DECODER",
  );
  if (!embedded && !files.codec) {
    throw new Error("Missing speech_tokenizer/model.safetensors: this artifact has no embedded codec. Select its sidecar or reconvert with ftts convert --codec.");
  }
  const keys = [...TEXT_KEYS, ...(embedded ? [] : ["codec"])];
  const bytesTotal = keys.reduce((sum, key) => sum + files[key].size, 0);
  const result = {
    fttsq: { asset: "local-model.fttsq", bytes: files.fttsq.size, file: files.fttsq },
  };
  if (!embedded) result.codec = { asset: "local-codec.safetensors", bytes: files.codec.size, file: files.codec };
  let verified = 0;
  for (const key of keys) {
    signal.throwIfAborted();
    const file = files[key];
    onProgress({ asset: file.name, bytesDone: verified, bytesTotal });
    const digest = await digestBlob(file, HASH_SLICE, bytes => {
      signal.throwIfAborted();
      onProgress({ asset: file.name, bytesDone: verified + bytes, bytesTotal });
    });
    signal.throwIfAborted();
    if (digest !== pins[key].sha256) throw new Error(`SHA-256 mismatch for ${file.name}; use the pinned codec and tokenizer files.`);
    verified += file.size;
    if (key !== "codec") result[key] = await file.text();
  }
  signal.throwIfAborted();
  return result;
}
