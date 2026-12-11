import assert from "node:assert/strict";
import test from "node:test";
import { normalizeSynthesisSeed } from "./synthesis-seed.js";

test("seeds keep every unsigned 64-bit integer bit in a canonical decimal string", () => {
  for (const value of ["0", "42", "9007199254740991", "9007199254740992", "9007199254740993", "18446744073709551615"]) {
    assert.equal(normalizeSynthesisSeed(value), value);
    assert.equal(normalizeSynthesisSeed(BigInt(value)), value);
  }
  for (const value of [undefined, null, "", "  ", 0, "0000"]) assert.equal(normalizeSynthesisSeed(value), "0");
  assert.equal(normalizeSynthesisSeed(" \t0009007199254740993\n"), "9007199254740993");
  assert.equal(normalizeSynthesisSeed(9007199254740991), "9007199254740991");
});

test("bad, out-of-range, and already-rounded seeds fail instead of changing the requested synthesis", () => {
  for (const value of ["-1", "+1", "1.0", "1e3", "0x10", "12oops", "1 2", "∞", "１２", "18446744073709551616",
    "9".repeat(10000), -1, 1.5, NaN, Infinity, 9007199254740992, 18446744073709551615, -1n, 18446744073709551616n,
    false, true, {}, [], [42]]) {
    assert.throws(() => normalizeSynthesisSeed(value), /Seed must.*18446744073709551615/);
  }
});
