// Keep recovery usable when the main page's module graph or Wasm build fails.
// The reset-page test checks these names against the shipped manifest.
const modelFiles = [
  "qwen3-tts-12hz-0.6b-base.fttsq",
  "speech_tokenizer_model.safetensors",
  "vocab.json",
  "merges.txt",
  "tokenizer_config.json",
];
const cacheEntries = ["verified.json", ...modelFiles.flatMap((name) => [name, name + ".part"])];
const clear = document.getElementById("clear");
const stats = document.getElementById("stats");
const out = document.getElementById("out");

function say(text, cls = "") {
  out.textContent = text;
  out.className = cls;
}

async function inspectCache(remove) {
  const root = await navigator.storage.getDirectory();
  const rows = [];
  let total = 0;
  let removed = 0;
  for (const name of cacheEntries) {
    try {
      const handle = await root.getFileHandle(name);
      if (remove) {
        await root.removeEntry(name);
        removed += 1;
      } else {
        const size = (await handle.getFile()).size;
        total += size;
        rows.push(`${(size / 1024 ** 2).toFixed(1)} MB  ${name}`);
      }
    } catch (error) {
      if (error.name !== "NotFoundError") throw new Error(`${name}: ${error.message}`, { cause: error });
    }
  }
  return { rows, total, removed };
}

async function run(remove) {
  clear.disabled = stats.disabled = true;
  say(remove ? "Waiting to clear the model cache…" : "Checking the model cache…");
  try {
    const inspect = () => inspectCache(remove);
    const { rows, total, removed } = navigator.locks
      ? await navigator.locks.request("ftts-model-cache", inspect)
      : await inspect();
    const gb = (total / 1024 ** 3).toFixed(2);
    if (remove) {
      try {
        localStorage.removeItem("ftts-last-stage");
        localStorage.removeItem("ftts-autoload-blocked");
      } catch { /* private mode */ }
      say(`Deleted ${removed} cached file(s).\nThe playground can download the model again.`, "ok");
    } else {
      let note = "";
      try {
        const last = JSON.parse(localStorage.getItem("ftts-last-stage") ?? "null");
        if (last?.stage) note = `\nLast visit stopped at: ${last.stage}${last.detail ? ` [${last.detail}]` : ""}`;
      } catch { /* private mode */ }
      say((rows.join("\n") || "No cached model files.") + `\nTotal ${gb} GB` + note);
    }
  } catch (error) {
    say(`Failed: ${error.message}`, "fail");
  } finally {
    clear.disabled = stats.disabled = false;
  }
}

clear.onclick = () => run(true);
stats.onclick = () => run(false);
