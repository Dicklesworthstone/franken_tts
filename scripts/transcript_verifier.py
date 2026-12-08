#!/usr/bin/env python3
"""Adapt independent, offline ASR results to the enrollment verifier protocol.

This is a reference companion, NOT a speech recognizer. It never obtains recognition by
copying the request's reference transcript. A separate recognizer must already have produced
`<audio_path>.asr.json`, containing:

  {"audio_sha256": "<SHA-256 of the exact source recording>",
   "recognized_transcript": "<independently recognized words>",
   "confidence": 0.95, "alignment_confidence": 0.91}

An empty recognized transcript records that the recognizer found no words. The audio hash
and confidence are still required. Omit alignment confidence if the recognizer did not measure it.
The optional sidecar `schema_version`, if present, must be 1. Confidence values are finite
numbers in [0, 1], supplied by the recognizer rather than invented by this adapter. The source
hash binds the sidecar to the recording; it does not authenticate who produced the recognition
or establish its accuracy. FrankenTTS performs the text comparison and enrollment-mode decision.

Use the executable script with `ftts enroll ... --transcript-verifier /path/to/this/script`.
Add `--transcribe` to adopt the independently recognized words: an empty request transcript
asks for transcription, while the source hash is still checked before returning any words.
For a differently named sidecar, an executable wrapper may run this script with
`--recognition-json PATH`. One v1 JSON request arrives on stdin, one v1 JSON response goes to
stdout; errors go only to stderr with a nonzero exit. All work is offline and uses Python's
standard library. Nothing is written during verification. Run `--self-test` for local tests.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import re
import sys
from pathlib import Path
from typing import BinaryIO

SCHEMA_VERSION = 1
MAX_REQUEST_BYTES = 512 * 1024
MAX_SIDECAR_BYTES = 256 * 1024
MAX_RESPONSE_BYTES = 256 * 1024
MAX_TRANSCRIPT_BYTES = 64 * 1024


class VerificationError(ValueError):
    """Malformed or unbound evidence must never become a successful verifier response."""


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise VerificationError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise VerificationError(f"nonfinite JSON number {value!r}")


def read_object(stream: BinaryIO, limit: int, description: str) -> dict:
    raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise VerificationError(f"{description} exceeds {limit} bytes")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except (UnicodeError, ValueError, RecursionError) as error:
        raise VerificationError(f"invalid {description} JSON: {error}") from error
    if not isinstance(value, dict):
        raise VerificationError(f"{description} must be one JSON object")
    return value


def _fields(value: dict, required: set[str], optional: set[str], description: str) -> None:
    missing = required - value.keys()
    unknown = value.keys() - required - optional
    if missing:
        raise VerificationError(f"{description} is missing {', '.join(sorted(missing))}")
    if unknown:
        raise VerificationError(f"{description} has unknown fields {', '.join(sorted(unknown))}")


def _version(value: object, description: str) -> None:
    if type(value) is not int or value != SCHEMA_VERSION:
        raise VerificationError(f"{description} schema_version must be {SCHEMA_VERSION}")


def _transcript(value: object, description: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise VerificationError(f"{description} must be a string")
    if len(value.encode("utf-8")) > MAX_TRANSCRIPT_BYTES:
        raise VerificationError(f"{description} exceeds {MAX_TRANSCRIPT_BYTES} UTF-8 bytes")
    if not allow_empty and not value.strip():
        raise VerificationError(f"{description} is empty")
    return value


def _confidence(value: object, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VerificationError(f"{description} must be a number in [0, 1]")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise VerificationError(f"{description} must be finite and in [0, 1]")
    return float(value)


def verify_request(request: dict, recognition_json: Path | None = None) -> dict:
    """Return only source-bound external evidence; the request text is never a fallback."""
    _fields(
        request,
        {"schema_version", "audio_path", "sample_rate_hz", "sample_count", "transcript"},
        {"language"},
        "request",
    )
    _version(request["schema_version"], "request")
    if request["transcript"] != "":
        _transcript(request["transcript"], "reference transcript")
    for field, maximum in [("sample_rate_hz", 2**32 - 1), ("sample_count", 2**64 - 1)]:
        value = request[field]
        if type(value) is not int or not 0 < value <= maximum:
            raise VerificationError(f"request {field} must be a positive bounded integer")
    language = request.get("language")
    if language is not None and (
        not isinstance(language, str) or not language.strip() or len(language) > 128
    ):
        raise VerificationError("request language must be null or a nonempty short string")
    source = request["audio_path"]
    if not isinstance(source, str) or not source or "\0" in source:
        raise VerificationError("request audio_path must name a local source file")
    audio = Path(source)
    if not audio.is_absolute() or not audio.is_file():
        raise VerificationError("request audio_path must be an absolute local file path")
    sidecar_path = recognition_json if recognition_json is not None else Path(source + ".asr.json")
    if not sidecar_path.is_file():
        raise VerificationError(f"independent ASR sidecar is not a local file: {sidecar_path}")
    with sidecar_path.open("rb") as stream:
        sidecar = read_object(stream, MAX_SIDECAR_BYTES, "ASR sidecar")
    _fields(
        sidecar,
        {"audio_sha256", "recognized_transcript", "confidence"},
        {"schema_version", "alignment_confidence"},
        "ASR sidecar",
    )
    if "schema_version" in sidecar:
        _version(sidecar["schema_version"], "ASR sidecar")
    expected_hash = sidecar["audio_sha256"]
    if not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
        raise VerificationError("ASR sidecar audio_sha256 must be 64 lowercase hexadecimal digits")
    response = {
        "schema_version": SCHEMA_VERSION,
        "recognized_transcript": _transcript(
            sidecar["recognized_transcript"], "recognized transcript", allow_empty=True
        ),
        "confidence": _confidence(sidecar["confidence"], "recognition confidence"),
    }
    alignment = sidecar.get("alignment_confidence")
    if alignment is not None:
        response["alignment_confidence"] = _confidence(alignment, "alignment confidence")
    source_hash = hashlib.sha256()
    with audio.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            source_hash.update(chunk)
    if not hmac.compare_digest(source_hash.hexdigest(), expected_hash):
        raise VerificationError("ASR sidecar audio_sha256 does not match the source recording")
    return response


def _self_test() -> int:
    import io
    import subprocess
    import tempfile
    import unittest

    class AdapterTests(unittest.TestCase):
        def setUp(self):
            self.directory = tempfile.TemporaryDirectory(prefix="ftts-verifier-adapter-")
            self.addCleanup(self.directory.cleanup)
            self.audio = Path(self.directory.name).resolve() / "reference with spaces;literal.wav"
            self.audio.write_bytes(b"an owned recording's original container bytes")
            self.sidecar = Path(str(self.audio) + ".asr.json")
            self.evidence = {
                "audio_sha256": hashlib.sha256(self.audio.read_bytes()).hexdigest(),
                "recognized_transcript": "These words came from independent recognition.",
                "confidence": 0.96,
            }
            self.sidecar.write_text(json.dumps(self.evidence), encoding="utf-8")
            self.request = {
                "schema_version": 1,
                "audio_path": str(self.audio),
                "sample_rate_hz": 24_000,
                "sample_count": 144_000,
                "transcript": "This deliberately wrong supplied transcript must never be echoed.",
                "language": "en",
            }

        def test_independent_evidence_survives_without_echoing_the_request(self):
            result = verify_request(self.request)
            self.assertEqual(result["recognized_transcript"], self.evidence["recognized_transcript"])
            self.assertNotEqual(result["recognized_transcript"], self.request["transcript"])
            self.assertNotIn("alignment_confidence", result)
            self.evidence["alignment_confidence"] = 0.93
            self.sidecar.write_text(json.dumps(self.evidence), encoding="utf-8")
            self.assertEqual(verify_request(self.request)["alignment_confidence"], 0.93)

        def test_changed_source_fails_hash_binding(self):
            self.audio.write_bytes(b"a different recording at the same path")
            with self.assertRaisesRegex(VerificationError, "does not match"):
                verify_request(self.request)

        def test_empty_request_uses_the_same_source_bound_recognition(self):
            self.request["transcript"] = ""
            result = verify_request(self.request)
            self.assertEqual(result["recognized_transcript"], self.evidence["recognized_transcript"])
            self.audio.write_bytes(b"changed audio")
            with self.assertRaisesRegex(VerificationError, "does not match"):
                verify_request(self.request)

        def test_audio_only_subprocess_preserves_an_empty_recognition_and_checks_its_hash(self):
            self.request["transcript"] = ""
            self.evidence["recognized_transcript"] = ""
            self.evidence["confidence"] = 0.0
            self.sidecar.write_text(json.dumps(self.evidence), encoding="utf-8")

            def transcribe():
                return subprocess.run(
                    [sys.executable, str(Path(__file__).resolve())],
                    input=json.dumps(self.request).encode("utf-8"),
                    capture_output=True, check=False, timeout=10,
                )

            result = transcribe()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), {
                "schema_version": 1, "recognized_transcript": "", "confidence": 0.0,
            })
            self.audio.write_bytes(b"different waveform")
            result = transcribe()
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")
            self.assertIn(b"does not match", result.stderr)

        def test_explicit_sidecar_path_and_clean_stdout_contract(self):
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--recognition-json", str(self.sidecar)],
                input=json.dumps(self.request).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=3,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, b"")
            self.assertEqual(len(result.stdout.splitlines()), 1)
            self.assertEqual(json.loads(result.stdout)["recognized_transcript"], self.evidence["recognized_transcript"])

        def test_malformed_sidecar_never_produces_success_stdout(self):
            self.sidecar.write_text("not JSON", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve())],
                input=json.dumps(self.request).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=3,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")
            self.assertIn(b"invalid ASR sidecar JSON", result.stderr)

        def test_strict_numeric_schema_and_json_validation(self):
            for confidence in [True, None, "high", -0.01, 1.01, float("inf"), float("nan")]:
                with self.subTest(confidence=confidence):
                    self.evidence["confidence"] = confidence
                    self.sidecar.write_text(json.dumps(self.evidence), encoding="utf-8")
                    with self.assertRaises(VerificationError):
                        verify_request(self.request)
            for raw in [b"[]", b'{"x":1,"x":2}', b'{"confidence":NaN}', b"{broken"]:
                with self.assertRaises(VerificationError):
                    read_object(io.BytesIO(raw), MAX_REQUEST_BYTES, "request")
            with self.assertRaisesRegex(VerificationError, "exceeds"):
                read_object(io.BytesIO(b"x" * (MAX_REQUEST_BYTES + 1)), MAX_REQUEST_BYTES, "request")
            self.request["schema_version"] = True
            with self.assertRaisesRegex(VerificationError, "schema_version"):
                verify_request(self.request)

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(AdapterTests)
    )
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recognition-json", type=Path, help="read this independent ASR sidecar instead of <audio_path>.asr.json")
    parser.add_argument("--self-test", action="store_true", help="run bounded adapter/contract tests without an ASR model")
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    try:
        request = read_object(sys.stdin.buffer, MAX_REQUEST_BYTES, "request")
        response = verify_request(request, args.recognition_json)
        encoded = json.dumps(response, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(encoded) > MAX_RESPONSE_BYTES:
            raise VerificationError(f"response exceeds {MAX_RESPONSE_BYTES} bytes")
        sys.stdout.buffer.write(encoded)
        sys.stdout.buffer.flush()
    except (OSError, ValueError, UnicodeError, OverflowError) as error:
        print(f"transcript verifier: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
