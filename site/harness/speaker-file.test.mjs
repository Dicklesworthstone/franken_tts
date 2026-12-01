// Exercise the shipped playground's local voice file controls without downloading a model.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { serve } from "./serve.mjs";

const siteDir = fileURLToPath(new URL("../", import.meta.url));
const fixture = await readFile(new URL("../../crates/ftts-cli/presets/aria.spk", import.meta.url));
const { server, port } = await serve({ siteDir, modelFiles: {} });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(`http://127.0.0.1:${port}/`);
  await page.waitForSelector("#voice option[value=matt]", { state: "attached" });
  const save = page.locator("#export-voice");
  assert.equal(await save.isDisabled(), true);
  const choosing = page.waitForEvent("filechooser");
  await page.locator("#import-voice").click();
  await (await choosing).setFiles({ name: "Aria!.spk", mimeType: "application/octet-stream", buffer: fixture });
  await page.waitForFunction(() => !document.querySelector("#export-voice").disabled);
  assert.equal(await page.locator("#voice").inputValue(), "__cloned__");
  assert.equal(await page.locator("#voice-character").textContent(), "Aria!");
  assert.equal(await page.locator("#speak").isDisabled(), true);

  const corrupt = Buffer.from(fixture);
  corrupt.writeFloatLE(Infinity, 4 * 9);
  await page.locator("#voice-file").setInputFiles({
    name: "corrupt.spk", mimeType: "application/octet-stream", buffer: corrupt,
  });
  await page.waitForFunction(() => document.querySelector("#error").textContent.includes("index 9"));
  assert.equal(await page.locator("#voice-character").textContent(), "Aria!");

  const downloading = page.waitForEvent("download");
  await save.click();
  const download = await downloading;
  assert.equal(download.suggestedFilename(), "Aria.spk");
  assert.deepEqual(await readFile(await download.path()), fixture);
  await page.locator("#voice").selectOption("matt");
  assert.equal(await save.isDisabled(), true);
  assert.deepEqual(errors, []);
  console.log("ok: imported and exported a native speaker file byte-for-byte, preserved voice after an invalid import");
} finally {
  await browser.close();
  server.close();
}
