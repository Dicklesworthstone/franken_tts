// Read a bounded, uncompressed WAV reference without asking the browser to decode
// an unknown compressed duration. Only the mono samples and a small input block
// are allocated after the complete file geometry has been checked.
// A RIFF/WAVE length is a u32 counting bytes after the first eight. Large
// recordings stay on disk; only headers and blocks in the chosen interval are read.
export const MAX_REFERENCE_FILE_BYTES = 0xffffffff + 8;
const MAX_REFERENCE_SECONDS = 60;
const MIN_REFERENCE_SECONDS = 3;
const READ_BYTES = 256 * 1024;

async function readExactly(file, offset, length, signal) {
  signal?.throwIfAborted();
  const bytes = await file.slice(offset, offset + length).arrayBuffer();
  signal?.throwIfAborted();
  if (bytes.byteLength !== length) throw new Error("The WAV file ended before its declared audio data.");
  return new DataView(bytes);
}

function tag(view, offset) {
  return String.fromCharCode(...new Uint8Array(view.buffer, view.byteOffset + offset, 4));
}

function readFormat(view) {
  if (view.byteLength < 16) throw new Error("The WAV format header is incomplete.");
  let format = view.getUint16(0, true);
  const channels = view.getUint16(2, true);
  const sampleRate = view.getUint32(4, true);
  const blockAlign = view.getUint16(12, true);
  const bits = view.getUint16(14, true);
  if (format === 0xfffe) {
    if (view.byteLength < 40 || view.getUint16(16, true) < 22) {
      throw new Error("The extensible WAV format header is incomplete.");
    }
    const subtypeSuffix = [0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113];
    if (!subtypeSuffix.every((byte, index) => view.getUint8(28 + index) === byte)) {
      throw new Error("Choose a PCM or 32-bit float WAV recording.");
    }
    format = view.getUint32(24, true);
    const validBits = view.getUint16(18, true) || bits;
    if (validBits > bits || (format === 3 && validBits !== 32)) {
      throw new Error("The WAV sample precision is invalid.");
    }
  }
  if ((format !== 1 || ![8, 16, 24, 32].includes(bits)) && !(format === 3 && bits === 32)) {
    throw new Error("Choose an uncompressed PCM or 32-bit float WAV recording.");
  }
  if (channels < 1 || channels > 8 || sampleRate < 8000 || sampleRate > 192000) {
    throw new Error("The recording needs 1–8 channels and a sample rate from 8 to 192 kHz.");
  }
  if (blockAlign !== channels * bits / 8 || view.getUint32(8, true) !== sampleRate * blockAlign) {
    throw new Error("The WAV sample layout does not match its format header.");
  }
  return { format, channels, sampleRate, blockAlign, bits };
}

function sampleReader({ format, bits }) {
  if (format === 3) return (view, offset) => view.getFloat32(offset, true);
  if (bits === 8) return (view, offset) => (view.getUint8(offset) - 128) / 128;
  if (bits === 16) return (view, offset) => view.getInt16(offset, true) / 32768;
  if (bits === 24) {
    return (view, offset) => {
      const value = view.getUint16(offset, true) | (view.getUint8(offset + 2) << 16);
      return ((value << 8) >> 8) / 8388608;
    };
  }
  return (view, offset) => view.getInt32(offset, true) / 2147483648;
}

export function referenceInterval(startSeconds, endSeconds, { frames, sampleRate }) {
  const start = Math.round(startSeconds * sampleRate);
  const end = Math.round(endSeconds * sampleRate);
  if (!Number.isFinite(startSeconds) || !Number.isFinite(endSeconds) ||
      startSeconds < 0 || endSeconds > frames / sampleRate || start < 0 || end > frames ||
      end - start < MIN_REFERENCE_SECONDS * sampleRate || end - start > MAX_REFERENCE_SECONDS * sampleRate) {
    throw new Error("Choose a 3–60 second interval within the recording.");
  }
  return { start, end };
}

export async function readReferenceWav(file, { signal, chooseInterval } = {}) {
  if (!Number.isSafeInteger(file.size) || file.size < 12 || file.size > MAX_REFERENCE_FILE_BYTES) {
    throw new Error("Choose a RIFF WAV recording up to 4 GiB.");
  }
  const header = await readExactly(file, 0, 12, signal);
  if (tag(header, 0) !== "RIFF" || tag(header, 8) !== "WAVE") {
    throw new Error("Choose a WAV recording. Export other audio formats as PCM WAV first.");
  }
  const end = header.getUint32(4, true) + 8;
  if (end < 12 || end > file.size) throw new Error("The WAV file is truncated.");
  let format = null;
  const audio = [];
  let dataBytes = 0;
  let chunks = 0;
  for (let offset = 12; offset < end;) {
    if (++chunks > 4096 || end - offset < 8) throw new Error("The WAV chunk index is invalid.");
    const chunk = await readExactly(file, offset, 8, signal);
    const kind = tag(chunk, 0);
    const size = chunk.getUint32(4, true);
    const start = offset + 8;
    offset = start + size + (size % 2);
    if (offset > end) throw new Error("The WAV file contains a truncated chunk.");
    if (kind === "fmt ") {
      if (format) throw new Error("The WAV file contains conflicting format headers.");
      format = readFormat(await readExactly(file, start, Math.min(size, 40), signal));
    } else if (kind === "data") {
      audio.push({ start, size });
      dataBytes += size;
    }
  }
  if (!format || !audio.length) throw new Error("The WAV file is missing its format or audio data.");
  if (audio.some(({ size }) => size % format.blockAlign !== 0)) {
    throw new Error("The WAV file ends in a partial audio frame.");
  }
  const samples = dataBytes / format.blockAlign;
  if (samples < MIN_REFERENCE_SECONDS * format.sampleRate) {
    throw new Error("Choose a 3–60 second recording or excerpt of one speaker.");
  }
  const info = { frames: samples, sampleRate: format.sampleRate };
  const duration = samples / format.sampleRate;
  const choice = chooseInterval ? await chooseInterval(info) : { startSeconds: 0, endSeconds: duration };
  signal?.throwIfAborted();
  const range = referenceInterval(choice.startSeconds, choice.endSeconds, info);
  const pcm = new Float32Array(range.end - range.start);
  const readSample = sampleReader(format);
  const step = format.bits / 8;
  const blockBytes = Math.floor(READ_BYTES / format.blockAlign) * format.blockAlign;
  let output = 0;
  let firstFrame = 0;
  for (const { start, size } of audio) {
    // Timeline coordinates span every data chunk; metadata and padding between
    // chunks do not occupy samples. Seek directly to the overlap.
    const nextFrame = firstFrame + size / format.blockAlign;
    const from = Math.max(range.start, firstFrame) - firstFrame;
    const to = Math.min(range.end, nextFrame) - firstFrame;
    firstFrame = nextFrame;
    for (let offset = from * format.blockAlign; offset < to * format.blockAlign; offset += blockBytes) {
      const data = await readExactly(file, start + offset, Math.min(blockBytes, to * format.blockAlign - offset), signal);
      for (let frame = 0; frame < data.byteLength; frame += format.blockAlign) {
        let sum = 0;
        for (let channel = 0; channel < format.channels; channel++) {
          const value = readSample(data, frame + channel * step);
          if (!Number.isFinite(value)) throw new Error("The WAV recording contains a non-finite audio sample.");
          sum += value;
        }
        pcm[output++] = sum / format.channels;
      }
    }
  }
  return { pcm, sampleRate: format.sampleRate };
}
