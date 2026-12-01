// Exercise the recovery page's shipped script with the same cache ownership and
// file allowlist as the normal page. This path must work without the engine.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";
import { MODEL_FILES } from "../model-manifest.js";

test("standalone reset waits for other cache users and removes only owned files", async () => {
  const page = readFileSync(new URL("../reset.html", import.meta.url), "utf8");
  const src = /<script type="module" src="([^"]+)"><\/script>/.exec(page);
  assert.ok(src, "the deployed CSP requires an external same-origin script");
  const code = readFileSync(new URL(src[1], new URL("../reset.html", import.meta.url)), "utf8");
  const owned = ["verified.json", ...MODEL_FILES.flatMap(({ asset }) => [asset, asset + ".part"])];
  const files = new Set([...owned, "notes.txt", "projects"]);
  const removed = [];
  let locked = false;
  let release;
  const occupied = new Promise((resolve) => { release = resolve; });
  const elements = { clear: {}, stats: {}, out: {} };
  const local = new Map([["ftts-last-stage", '{"stage":"load"}']]);
  let denied = true;
  const root = {
    async getFileHandle(name) {
      assert.equal(locked, true);
      if (!files.has(name)) throw new DOMException("missing", "NotFoundError");
      return { getFile: async () => ({ size: 4096 }) };
    },
    async removeEntry(name, options) {
      assert.equal(locked, true);
      assert.equal(options?.recursive, undefined);
      if (denied && name === "verified.json") throw new Error("busy");
      removed.push(name);
      files.delete(name);
    },
  };
  vm.runInNewContext(code, {
    document: { getElementById: (id) => elements[id] },
    navigator: {
      locks: { async request(name, op) {
        assert.equal(name, "ftts-model-cache");
        await occupied;
        assert.equal(locked, false);
        locked = true;
        try { return await op(); } finally { locked = false; }
      } },
      storage: { getDirectory: async () => root },
    },
    localStorage: { getItem: (key) => local.get(key), removeItem: (key) => local.delete(key) },
  });
  const attempt = elements.clear.onclick();
  assert.equal(elements.clear.disabled, true);
  assert.deepEqual(removed, []);
  release();
  await attempt;
  assert.match(elements.out.textContent, /verified\.json.*busy/);
  assert.deepEqual(removed, []);
  assert.ok(local.has("ftts-last-stage"));
  assert.equal(elements.clear.disabled, false);
  await elements.stats.onclick();
  assert.match(elements.out.textContent, /tokenizer_config\.json/);
  assert.doesNotMatch(elements.out.textContent, /notes\.txt|projects/);
  denied = false;
  await elements.clear.onclick();
  assert.equal(elements.out.className, "ok");
  assert.deepEqual(removed, owned, "the verification marker must be removed first");
  assert.deepEqual([...files], ["notes.txt", "projects"]);
  assert.equal(local.has("ftts-last-stage"), false);
  await elements.clear.onclick();
  assert.match(elements.out.textContent, /Deleted 0/);
});
