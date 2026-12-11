// The native CLI and Wasm ABI both use an unsigned 64-bit seed. Keep it as a
// decimal string on the page and wire so JavaScript never rounds it through Number.
export function normalizeSynthesisSeed(value) {
  if (value == null) return "0";
  const invalid = () => new Error("Seed must be a whole decimal number from 0 to 18446744073709551615.");
  if (typeof value === "number") {
    // Older callers send Numbers. Only the range that has already retained every
    // integer bit may be accepted; BigInt cannot repair a rounded Number.
    if (!Number.isSafeInteger(value) || value < 0) throw invalid();
    return String(value);
  }
  if (typeof value !== "string" && typeof value !== "bigint") throw invalid();
  const text = String(value).trim();
  if (!text) return "0";
  if (!/^[0-9]+$/u.test(text)) throw invalid();
  const digits = text.replace(/^0+(?=[0-9])/u, "");
  // Compare canonical decimals before BigInt conversion, bounding parse work
  // even when a malformed shared URL supplies an enormous integer.
  if (digits.length > 20 || (digits.length === 20 && digits > "18446744073709551615")) throw invalid();
  return digits;
}
