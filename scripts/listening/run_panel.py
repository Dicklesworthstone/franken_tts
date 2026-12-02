#!/usr/bin/env python3
"""franken_tts listening-panel harness — plan, run, analyse and gate on a listening panel.

    run_panel.py prepare   --manifest M --instance telephony_mulaw_8khz --ftts PATH --out DIR
    run_panel.py plan      --manifest M --instance I --out DIR
    run_panel.py simulate  --plan DIR --manifest M --out responses.jsonl [--identity-effect X ...]
    run_panel.py analyze   --plan DIR --manifest M --responses R [--objective O] --out verdict.json
    run_panel.py gate      --verdict verdict.json
    run_panel.py selftest  [--out DIR]

`gate` is the release binding: it exits non-zero unless every named bit for the instance is
`pass`, and it refuses to pass a verdict produced by a synthetic panel or under provisional
margins unless that is explicitly allowed. `selftest` is the standing CI proof that this
harness still detects degradation — a harness that only ever says PASS is worthless.

Exit codes (stable, quoted by docs/CONFORMANCE_AND_LISTENING.md):
    0  PASS
    1  FAIL                 — a real difference was detected
    2  INSUFFICIENT_POWER   — the panel could not decide; NOT a pass
    3  INVALID              — design violated, or a synthetic/provisional verdict at a gate
    4  usage / input error

Bead: frankentts-v-listening-25m.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tomllib
import wave
from pathlib import Path
from typing import Any, Literal, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import equivalence as eq  # noqa: E402
import protocol as pr  # noqa: E402

VERDICT_SCHEMA_VERSION = "1.0.0"

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_INSUFFICIENT = 2
EXIT_INVALID = 3
EXIT_USAGE = 4

BitState = Literal["pass", "fail", "insufficient_power", "not_required"]


# --------------------------------------------------------------------------------------
# Policy loading
# --------------------------------------------------------------------------------------


def load_margins(path: Path) -> dict[str, Any]:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != "1.0.0":
        raise pr.ProtocolError(f"margins schema {raw.get('schema_version')!r} unsupported")
    for required in ("owner", "statistics", "design", "screening", "families", "instances"):
        if required not in raw:
            raise pr.ProtocolError(f"margins file is missing the [{required}] section")
    if not raw["owner"].get("name"):
        raise pr.ProtocolError("margins [owner].name must name a person, not a team")
    # Output-channel profiles select existing metric families. Keeping them separate
    # avoids silently changing the pre-registered margins or their policy_version.
    profiles = tomllib.loads(Path(__file__).with_name("profiles.toml").read_text(encoding="utf-8"))
    if profiles.get("schema_version") != "1.0.0":
        raise pr.ProtocolError("output profiles schema unsupported")
    for name, cfg in profiles.get("instances", {}).items():
        if name in raw["instances"]:
            raise pr.ProtocolError(f"output profile {name!r} conflicts with a policy instance")
        raw["instances"][name] = cfg
    return raw


def instance_config(margins: dict[str, Any], instance: str) -> dict[str, Any]:
    try:
        return margins["instances"][instance]
    except KeyError:
        known = ", ".join(sorted(margins["instances"]))
        raise pr.ProtocolError(f"unknown protocol instance {instance!r}; known: {known}") from None


def _require_audio_profile(actual: Any, expected: dict[str, Any], source: str) -> None:
    """Compare every channel property, including types, not just a free-form label."""
    if (
        not isinstance(actual, dict)
        or actual != expected
        or any(type(actual.get(k)) is not type(v) for k, v in expected.items())
    ):
        raise pr.ProtocolError(f"{source}: audio_profile must be {expected!r}; got {actual!r}")


def _require_sha256(value: Any, source: str) -> str:
    if (
        not isinstance(value, str) or len(value) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in value)
    ):
        raise pr.ProtocolError(f"{source}: requires the SHA-256 of the actual audio file")
    return value.lower()


def _file_sha256(path: Path) -> str:
    try:
        if not path.is_file():
            raise pr.ProtocolError(f"cannot read audio/provenance file {path}: expected a regular file")
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise pr.ProtocolError(f"cannot read audio/provenance file {path}: {exc}") from exc


def _artifact_path(base_dir: Path, value: Any, source: str) -> Path:
    if not isinstance(value, str) or not value:
        raise pr.ProtocolError(f"{source}: requires a nonempty file path")
    return (base_dir / value).resolve()


def _verify_digest(path: Path, digest: Any, source: str) -> str:
    expected = _require_sha256(digest, source)
    actual = _file_sha256(path)
    if actual != expected:
        raise pr.ProtocolError(f"{source}: SHA-256 mismatch for {path}")
    return actual


def _mulaw_decode(sample: int) -> int:
    """G.711 mu-law reconstruction, including both positive and negative zero."""
    sample ^= 0xFF
    magnitude = (((sample & 0x0F) << 3) + 132) << ((sample & 0x70) >> 4)
    return 132 - magnitude if sample & 0x80 else magnitude - 132


_MULAW_PCM16 = tuple(struct.pack("<h", _mulaw_decode(value)) for value in range(256))
_MULAW_LEVELS = frozenset(_mulaw_decode(value) for value in range(256))


def _verify_playback(path: Path, *, ulaw_path: Path | None = None) -> int:
    """Read actual PCM frames; an optional raw capture must decode to the same bytes."""
    try:
        with wave.open(str(path), "rb") as playback:
            if (
                playback.getframerate() != 8000 or playback.getnchannels() != 1
                or playback.getsampwidth() != 2 or playback.getcomptype() != "NONE"
            ):
                raise pr.ProtocolError(f"{path}: playback must be 8 kHz mono 16-bit PCM WAV")
            frames = playback.getnframes()
            if frames <= 0:
                raise pr.ProtocolError(f"{path}: playback WAV contains no samples")
            # Opening the raw stream only when requested keeps ordinary profile
            # validation usable for independently prepared, hash-bound PCM stimuli.
            with contextlib.ExitStack() as stack:
                encoded = stack.enter_context(ulaw_path.open("rb")) if ulaw_path else None
                remaining = frames
                while remaining:
                    count = min(remaining, 8192)
                    pcm = playback.readframes(count)
                    if len(pcm) != count * 2:
                        raise pr.ProtocolError(f"{path}: truncated PCM playback data")
                    if encoded is not None:
                        decoded = b"".join(_MULAW_PCM16[value] for value in encoded.read(count))
                        if pcm != decoded:
                            raise pr.ProtocolError(f"{path}: playback differs from decoded mu-law samples")
                    elif any(sample[0] not in _MULAW_LEVELS for sample in struct.iter_unpack("<h", pcm)):
                        raise pr.ProtocolError(
                            f"{path}: PCM samples are outside G.711 mu-law reconstruction levels"
                        )
                    remaining -= count
                if playback.readframes(1):
                    raise pr.ProtocolError(f"{path}: incomplete PCM playback frame")
            return frames
    except (OSError, EOFError, wave.Error) as exc:
        raise pr.ProtocolError(f"cannot read playback WAV {path}: {exc}") from exc


def _receipt_object(receipt: dict[str, Any], key: str) -> dict[str, Any]:
    value = receipt.get(key)
    if not isinstance(value, dict):
        raise pr.ProtocolError(f"preparation receipt requires a {key} object")
    return value


def _receipt_count(value: Any, source: str) -> int:
    if type(value) is not int or value < 0 or value > (1 << 64) - 1:
        raise pr.ProtocolError(f"preparation receipt {source} must be a nonnegative u64")
    return value


def _validate_preparation(
    receipt: Any, expected: dict[str, Any], base_dir: Path,
    playback_path: Path, playback_sha256: str, playback_samples: int,
) -> None:
    if not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int:
        raise pr.ProtocolError("preparation receipt requires integer schema_version 1")
    if receipt["schema_version"] != 1:
        raise pr.ProtocolError("unsupported preparation receipt schema_version")
    _require_audio_profile(receipt.get("audio_profile"), expected, "preparation receipt")
    input_format = receipt.get("input_format")
    if input_format not in ("pcm", "mulaw-8khz"):
        raise pr.ProtocolError("preparation receipt has an unknown input_format")
    source = _receipt_object(receipt, "source")
    _artifact_path(base_dir, source.get("path"), "preparation source")
    _require_sha256(source.get("sha256"), "preparation source")
    playback = _receipt_object(receipt, "playback")
    if _artifact_path(base_dir, playback.get("path"), "preparation playback") != playback_path:
        raise pr.ProtocolError("preparation playback path does not match stimulus path")
    if _require_sha256(playback.get("sha256"), "preparation playback") != playback_sha256.lower():
        raise pr.ProtocolError("preparation playback SHA-256 does not match stimulus SHA-256")
    samples = _receipt_count(playback.get("samples"), "playback.samples")
    valid = _receipt_count(receipt.get("valid_samples"), "valid_samples")
    padding = _receipt_count(receipt.get("padding_samples"), "padding_samples")
    packets = _receipt_count(receipt.get("packets"), "packets")
    ulaw = _receipt_object(receipt, "ulaw")
    ulaw_path = _artifact_path(base_dir, ulaw.get("path"), "preparation ulaw")
    encoded_bytes = _receipt_count(ulaw.get("bytes"), "ulaw.bytes")
    _verify_digest(ulaw_path, ulaw.get("sha256"), "preparation ulaw")
    if (
        valid == 0 or samples != valid or playback_samples != valid
        or padding >= expected["packet_samples"] or valid + padding != encoded_bytes
        or encoded_bytes != packets * expected["packet_bytes"]
        or ulaw_path.stat().st_size != encoded_bytes
        or (input_format == "mulaw-8khz" and padding != 0)
    ):
        raise pr.ProtocolError("preparation receipt sample/packet counts do not match audio files")
    with ulaw_path.open("rb") as stream:
        stream.seek(valid)
        if stream.read(padding + 1) != b"\xff" * padding:
            raise pr.ProtocolError("preparation mu-law padding must contain only 0xff silence")
    _verify_playback(playback_path, ulaw_path=ulaw_path)


def validate_manifest_audio(cfg: dict[str, Any], manifest: pr.Manifest) -> None:
    expected = cfg.get("audio_profile")
    if expected is None:
        return
    verified: dict[tuple[Path, str], int] = {}
    for item in manifest.items:
        _require_audio_profile(item.audio_profile, expected, f"stimulus {item.item_id!r}")
        digest = _require_sha256(item.sha256, f"stimulus {item.item_id!r}")
        if item.role in ("incumbent", "candidate"):
            system = getattr(manifest, item.role)
            if item.system != system:
                raise pr.ProtocolError(
                    f"stimulus {item.item_id!r}: system {item.system!r} does not match "
                    f"comparison.{item.role} {system!r}"
                )
        path = _artifact_path(manifest.base_dir, item.path, f"stimulus {item.item_id!r}")
        cache_key = (path, digest)
        if cache_key not in verified:
            _verify_digest(path, digest, f"stimulus {item.item_id!r}")
            verified[cache_key] = _verify_playback(path)
        if item.preparation is not None:
            _validate_preparation(
                item.preparation, expected, manifest.base_dir, path, digest, verified[cache_key],
            )


def validate_plan_audio(
    cfg: dict[str, Any], instance: str, plan_meta: dict[str, Any]
) -> None:
    expected = cfg.get("audio_profile")
    if expected is None:
        if plan_meta.get("audio_profile") is not None:
            raise pr.ProtocolError("a channel-specific plan cannot be analysed as another instance")
        return
    _require_audio_profile(plan_meta.get("audio_profile"), expected, "plan")
    if plan_meta.get("instance") != instance or plan_meta.get("profile_version") != cfg["profile_version"]:
        raise pr.ProtocolError("plan instance/profile version does not match the requested analysis")


def validate_objective_audio(
    cfg: dict[str, Any], manifest: pr.Manifest, objective: dict[str, Any]
) -> None:
    expected = cfg.get("audio_profile")
    if expected is None:
        return
    comparison = {"incumbent": manifest.incumbent, "candidate": manifest.candidate}
    if objective.get("comparison") != comparison:
        raise pr.ProtocolError("objective.comparison must identify the same incumbent and candidate")
    profiles = objective.get("audio_profiles")
    if not isinstance(profiles, dict) or set(profiles) != {"incumbent", "candidate"}:
        raise pr.ProtocolError("objective.audio_profiles must declare both incumbent and candidate")
    for role in ("incumbent", "candidate"):
        _require_audio_profile(profiles[role], expected, f"objective {role}")


def cmd_prepare(args: argparse.Namespace) -> int:
    """Prepare every panel role with the native, model-free telephony converter."""
    margins = load_margins(args.margins)
    cfg = instance_config(margins, args.instance)
    if args.instance != "telephony_mulaw_8khz":
        raise pr.ProtocolError("prepare currently supports only telephony_mulaw_8khz")
    profile = cfg["audio_profile"]
    manifest_path = Path(args.manifest).resolve()
    manifest_sha256 = _file_sha256(manifest_path)
    manifest = pr.load_manifest(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("preparation") is not None:
        raise pr.ProtocolError("manifest is already prepared; refusing a second codec pass")
    output_dir = Path(args.out).resolve()
    output_manifest = output_dir / "manifest.json"
    executable = str(Path(args.ftts).resolve())
    jobs: list[tuple[dict[str, Any], Path, str, str, Path, Path]] = []
    output_paths = [output_manifest]
    for index, (entry, item) in enumerate(zip(payload["items"], manifest.items, strict=True)):
        if item.audio_profile is not None or item.preparation is not None:
            raise pr.ProtocolError(
                f"stimulus {item.item_id!r} is already channel-tagged/prepared; "
                "refusing a second codec pass"
            )
        if item.role in ("incumbent", "candidate") and item.system != getattr(manifest, item.role):
            raise pr.ProtocolError(f"stimulus {item.item_id!r}: system does not match comparison.{item.role}")
        input_format = entry.get("input_format", "pcm")
        if input_format not in ("pcm", "mulaw-8khz"):
            raise pr.ProtocolError(f"stimulus {item.item_id!r}: unknown input_format {input_format!r}")
        source_path = _artifact_path(manifest.base_dir, item.path, f"stimulus {item.item_id!r}")
        source_sha256 = _file_sha256(source_path)
        if item.sha256 is not None and _require_sha256(item.sha256, "source stimulus") != source_sha256:
            raise pr.ProtocolError(f"stimulus {item.item_id!r}: source SHA-256 mismatch")
        if input_format == "mulaw-8khz":
            size = source_path.stat().st_size
            if size == 0 or size % profile["packet_bytes"]:
                raise pr.ProtocolError(
                    f"stimulus {item.item_id!r}: raw mulaw-8khz input must contain nonempty whole "
                    f"{profile['packet_bytes']}-byte packets"
                )
        # Indexing plus a digest keeps arbitrary manifest identifiers out of paths.
        name = f"{index:05d}-{hashlib.sha256(str(item.item_id).encode()).hexdigest()[:16]}"
        ulaw_path, wav_path = output_dir / f"{name}.ulaw", output_dir / f"{name}.wav"
        output_paths.extend((ulaw_path, wav_path))
        jobs.append((entry, source_path, source_sha256, input_format, ulaw_path, wav_path))
    for path in output_paths:
        if path.exists() or path.is_symlink():
            raise pr.ProtocolError(f"refusing to overwrite existing preparation output {path}")
    if output_dir.exists() and not output_dir.is_dir():
        raise pr.ProtocolError(f"preparation output is not a directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared_items = []
    for entry, source_path, source_sha256, input_format, ulaw_path, wav_path in jobs:
        command = [
            executable, "prepare-telephony", str(source_path),
            "--ulaw-out", str(ulaw_path), "--wav-out", str(wav_path),
            "--input-format", input_format,
        ]
        try:
            result = subprocess.run(
                command, stdin=subprocess.DEVNULL, capture_output=True,
                text=True, encoding="utf-8", shell=False, check=False,
            )
        except (OSError, UnicodeError) as exc:
            raise pr.ProtocolError(f"native telephony preparation failed for {source_path}: {exc}") from exc
        if result.returncode:
            detail = (result.stderr.strip() or result.stdout.strip())[:2000]
            raise pr.ProtocolError(
                f"native telephony preparation failed for {source_path} "
                f"(exit {result.returncode}): {detail}"
            )
        try:
            receipt = json.loads(result.stdout)
        except (ValueError, TypeError) as exc:
            raise pr.ProtocolError("native telephony preparation did not return a JSON receipt") from exc
        playback_sha256 = _file_sha256(wav_path)
        samples = _verify_playback(wav_path)
        _validate_preparation(receipt, profile, output_dir, wav_path, playback_sha256, samples)
        source = receipt["source"]
        if (
            _artifact_path(output_dir, source["path"], "native source") != source_path
            or source["sha256"].lower() != source_sha256
            or _file_sha256(source_path) != source_sha256
            or receipt["input_format"] != input_format
            or _artifact_path(output_dir, receipt["ulaw"]["path"], "native ulaw") != ulaw_path
        ):
            raise pr.ProtocolError("native preparation receipt does not match the requested source/output")
        if input_format == "mulaw-8khz" and (
            receipt["valid_samples"] != source_path.stat().st_size
            or receipt["ulaw"]["sha256"].lower() != source_sha256
        ):
            raise pr.ProtocolError("native raw mu-law preparation must preserve the captured bytes")
        for part, path in (("source", source_path), ("ulaw", ulaw_path), ("playback", wav_path)):
            receipt[part]["path"] = os.path.relpath(path, output_dir)
        prepared = dict(entry)
        prepared.pop("input_format", None)  # The original input format lives in the receipt.
        prepared.update(
            path=os.path.relpath(wav_path, output_dir), sha256=playback_sha256,
            audio_profile=dict(profile), preparation=receipt,
        )
        prepared_items.append(prepared)
    if _file_sha256(manifest_path) != manifest_sha256:
        raise pr.ProtocolError("source manifest changed during preparation")
    payload["items"] = prepared_items
    payload["preparation"] = {
        "schema_version": 1, "instance": args.instance, "profile_version": cfg["profile_version"],
        "source_manifest": {"path": os.path.relpath(manifest_path, output_dir), "sha256": manifest_sha256},
    }
    # A failed conversion leaves its artifacts for inspection but cannot publish a
    # seemingly complete manifest. Exclusive creation also catches concurrent writers.
    with output_manifest.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"manifest": str(output_manifest), "items": len(prepared_items), "instance": args.instance}))
    return EXIT_PASS


# --------------------------------------------------------------------------------------
# Observation extraction
# --------------------------------------------------------------------------------------


def _panel_observations(
    family: str,
    spec: dict[str, Any],
    key: dict[str, dict[str, Any]],
    responses: Sequence[dict],
    manifest: pr.Manifest,
    kept_listeners: set[str],
) -> list[dict[str, Any]]:
    """One record per usable trial: the paired contrast plus every grouping factor."""
    roles = {i.item_id: i.role for i in manifest.items}
    out: list[dict[str, Any]] = []
    for resp in responses:
        trial = key.get(resp["trial_id"])
        if trial is None or trial["is_catch"] or trial["family"] != family:
            continue
        if trial["listener_id"] not in kept_listeners:
            continue
        slots: dict[str, str] = trial["slots"]
        if spec["kind"] == "identity_abx":
            choice = resp.get("choice")
            if choice not in slots:
                raise pr.ProtocolError(
                    f"trial {trial['trial_id']}: choice {choice!r} is not one of {sorted(slots)}"
                )
            value = 1.0 if roles.get(slots[choice]) == "candidate" else 0.0
        elif spec["kind"] == "mushra":
            ratings = resp.get("ratings") or {}
            cand = next((s for s, i in slots.items() if roles.get(i) == "candidate"), None)
            inc = next((s for s, i in slots.items() if roles.get(i) == "incumbent"), None)
            if cand is None or inc is None:
                raise pr.ProtocolError(
                    f"trial {trial['trial_id']} lacks a candidate/incumbent pair for MUSHRA"
                )
            if cand not in ratings or inc not in ratings:
                continue  # partially rated trial: dropped, and counted in the coverage report
            value = float(ratings[cand]) - float(ratings[inc])
        else:
            raise pr.ProtocolError(f"family {family!r} has unsupported panel kind {spec['kind']!r}")
        out.append(
            {
                "value": value,
                "listener_id": trial["listener_id"],
                "speaker_id": trial["speaker_id"],
                "text_id": trial["text_id"],
                "language": trial["language"],
                "regime": trial["regime"],
                "axes": list(trial["axes"]),
                "cell": "|".join(
                    (trial["speaker_id"], trial["text_id"], trial["language"], trial["regime"])
                ),
                "item": trial["trial_id"],
            }
        )
    return out


def _objective_observations(family_metric: str, objective: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in objective.get("metrics", []):
        if row.get("metric") != family_metric:
            continue
        out.append(
            {
                "value": float(row["candidate"]) - float(row["incumbent"]),
                "listener_id": "objective",
                "speaker_id": row["speaker_id"],
                "text_id": row["text_id"],
                "language": row.get("language", "und"),
                "regime": row.get("regime", "short"),
                "axes": list(row.get("axes", [])),
                "cell": "|".join(
                    (
                        row["speaker_id"],
                        row["text_id"],
                        row.get("language", "und"),
                        row.get("regime", "short"),
                    )
                ),
                "item": row["item_id"],
            }
        )
    return out


# --------------------------------------------------------------------------------------
# Family analysis
# --------------------------------------------------------------------------------------

_CLUSTER_KEY = {
    "by_listener": "listener_id",
    "by_speaker": "speaker_id",
    "by_text": "text_id",
    "by_language": "language",
}


def analyze_family(
    family: str,
    spec: dict[str, Any],
    observations: Sequence[dict[str, Any]],
    *,
    stats_cfg: dict[str, Any],
    required_axes: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    alpha = float(stats_cfg["alpha"])
    power = float(stats_cfg["power"])
    center = float(spec.get("center", 0.0))
    margin = float(spec["margin"])
    cluster_names = spec.get("cluster_analyses") or stats_cfg["cluster_analyses"]

    report: dict[str, Any] = {
        "label": spec["label"],
        "bit": spec["bit"],
        "source": spec["source"],
        "test": spec["test"],
        "center": center,
        "margin": margin,
        "sesoi_rationale": spec.get("sesoi_rationale", ""),
        "n_observations": len(observations),
        "clusters": {},
        "tail": {},
        "notes": [],
    }
    if not observations:
        report["decision"] = "INSUFFICIENT_POWER"
        report["notes"].append("NO_OBSERVATIONS: family has no usable data")
        return report

    decisions: list[str] = []
    for name in cluster_names:
        field = _CLUSTER_KEY.get(name)
        if field is None:
            raise pr.ProtocolError(f"unknown cluster analysis {name!r}")
        grouped = eq.group_by(observations, field)
        means = [math.fsum(o["value"] for o in rows) / len(rows) for rows in grouped.values()]
        if len(means) < 2:
            report["clusters"][name] = {
                "decision": "INSUFFICIENT_POWER",
                "notes": [f"only {len(means)} cluster(s) on {field}"],
            }
            decisions.append("INSUFFICIENT_POWER")
            continue
        if spec["test"] == "equivalence":
            result = eq.tost(means, center=center, margin=margin, alpha=alpha, power=power)
        else:
            result = eq.non_inferiority(
                means,
                center=center,
                margin=margin,
                worse_is=spec["worse_is"],
                alpha=alpha,
                power=power,
            )
        icc = eq.icc_oneway([[o["value"] for o in rows] for rows in grouped.values()])
        entry = result.to_dict()
        entry["cluster_field"] = field
        entry["icc"] = icc.to_dict()
        report["clusters"][name] = entry
        decisions.append(result.decision)

    if "FAIL_DIFFERENT" in decisions:
        report["decision"] = "FAIL_DIFFERENT"
    elif all(d == "PASS_EQUIVALENT" for d in decisions):
        report["decision"] = "PASS_EQUIVALENT"
    else:
        report["decision"] = "INSUFFICIENT_POWER"

    tail_cfg = spec.get("tail")
    if tail_cfg:
        unit_field = {"cell": "cell", "item": "item", "speaker": "speaker_id"}[tail_cfg["unit"]]
        scopes: list[tuple[str, list[dict[str, Any]]]] = [("overall", list(observations))]
        for axis in required_axes:
            scopes.append((axis, [o for o in observations if axis in o["axes"]]))
        for scope, rows in scopes:
            if scope != "overall" and len(rows) < int(tail_cfg["min_items_per_axis"]):
                report["tail"][scope] = {
                    "scope": scope,
                    "n_observations": len(rows),
                    "decision": "INSUFFICIENT_DATA",
                    "notes": [
                        f"REQUIRED_AXIS_UNDER_SAMPLED: {len(rows)} observations < "
                        f"{tail_cfg['min_items_per_axis']}"
                    ],
                }
                continue
            result = eq.tail_gate(
                [(o[unit_field], o["value"]) for o in rows],
                scope=scope,
                center=center,
                alpha=float(tail_cfg["alpha"]),
                tail=tail_cfg["tail"],
                min_obs_per_unit=int(tail_cfg["min_obs_per_unit"]),
                max_dropped_unit_fraction=float(tail_cfg["max_dropped_unit_fraction"]),
                null_permutations=int(tail_cfg["null_permutations"]),
                null_quantile=float(tail_cfg["null_quantile"]),
                slack=float(tail_cfg["slack"]),
                seed=seed,
            )
            report["tail"][scope] = result.to_dict()

    return report


# --------------------------------------------------------------------------------------
# Verdict assembly
# --------------------------------------------------------------------------------------

_DECISION_TO_BIT: dict[str, BitState] = {
    "PASS_EQUIVALENT": "pass",
    "FAIL_DIFFERENT": "fail",
    "INSUFFICIENT_POWER": "insufficient_power",
}
#  Ordering matters: a family that reports `pass` must be able to overwrite the initial
#  `not_required`, while `insufficient_power` and `fail` dominate everything below them.
_BIT_SEVERITY = {"not_required": 0, "pass": 1, "insufficient_power": 2, "fail": 3}


def _worst(a: BitState, b: BitState) -> BitState:
    return a if _BIT_SEVERITY[a] >= _BIT_SEVERITY[b] else b


def build_verdict(
    *,
    margins: dict[str, Any],
    instance: str,
    plan_meta: dict[str, Any],
    family_reports: dict[str, dict[str, Any]],
    screening: dict[str, pr.ScreeningOutcome],
    design: dict[str, Any],
    synthetic: bool,
) -> dict[str, Any]:
    cfg = instance_config(margins, instance)
    bits: dict[str, BitState] = {"design_valid": "pass" if design["valid"] else "fail"}

    tail_bit: BitState = "not_required"
    for report in family_reports.values():
        bit_name = report["bit"]
        state = _DECISION_TO_BIT.get(report.get("decision", ""), "insufficient_power")
        bits[bit_name] = _worst(bits.get(bit_name, "not_required"), state)
        for scope_report in report.get("tail", {}).values():
            decision = scope_report.get("decision")
            state = {
                "PASS": "pass",
                "FAIL": "fail",
                "INSUFFICIENT_DATA": "insufficient_power",
            }.get(decision, "insufficient_power")
            tail_bit = _worst(tail_bit, state)  # type: ignore[arg-type]
    bits["tail_cvar_bound"] = tail_bit

    if design["valid"] and all(b in ("pass", "not_required") for b in bits.values()):
        overall = "PASS"
    elif not design["valid"]:
        overall = "INVALID"
    elif any(b == "fail" for b in bits.values()):
        overall = "FAIL"
    else:
        overall = "INSUFFICIENT_POWER"

    verdict = {
        "schema_version": VERDICT_SCHEMA_VERSION,
        "policy_version": margins["policy_version"],
        "calibration_status": margins["calibration_status"],
        "owner": margins["owner"]["name"],
        "instance": instance,
        "instance_label": cfg["label"],
        "blocks_release": bool(cfg.get("blocks_release", False)),
        "objective_only": bool(cfg.get("objective_only", False)),
        "consumers": list(cfg.get("consumers", [])),
        "corpus_id": plan_meta.get("corpus_id"),
        "incumbent": plan_meta.get("incumbent"),
        "candidate": plan_meta.get("candidate"),
        "seed": plan_meta.get("seed"),
        "synthetic_panel": synthetic,
        "is_quality_claim": not synthetic,
        "bits": bits,
        "overall": overall,
        "design": design,
        "screening": {
            "kept": sorted(s.listener_id for s in screening.values() if s.kept),
            "rejected": [s.to_dict() for s in screening.values() if not s.kept],
        },
        "families": family_reports,
    }
    if cfg.get("audio_profile") is not None:
        verdict["audio_profile"] = cfg["audio_profile"]
        verdict["profile_version"] = cfg["profile_version"]
    return verdict


def validate_design(
    margins: dict[str, Any],
    cfg: dict[str, Any],
    *,
    kept_listeners: set[str],
    observations_by_family: dict[str, Sequence[dict[str, Any]]],
) -> dict[str, Any]:
    design_cfg = margins["design"]
    problems: list[str] = []
    panel_families = [
        f for f in cfg["families"] if margins["families"][f]["source"] == "panel"
    ]
    objective_families = [
        f for f in cfg["families"] if margins["families"][f]["source"] == "objective"
    ]

    if panel_families and not cfg.get("objective_only", False):
        if len(kept_listeners) < int(design_cfg["panel_size_post_screen"]):
            problems.append(
                f"panel size after screening {len(kept_listeners)} < required "
                f"{design_cfg['panel_size_post_screen']}"
            )
    if cfg.get("objective_only", False) and panel_families:
        problems.append(
            "objective_only instance declares panel families; a Tier-0 screen may not "
            "borrow a human bit"
        )

    # Coverage is checked per family, not pooled: a large objective corpus must not paper
    # over a panel that only ever heard three speakers.
    speakers: set[str] = set()
    texts: set[str] = set()
    languages: set[str] = set()
    for family in cfg["families"]:
        rows = observations_by_family.get(family, [])
        fam_speakers = {o["speaker_id"] for o in rows}
        fam_texts = {o["text_id"] for o in rows}
        fam_languages = {o["language"] for o in rows}
        speakers |= fam_speakers
        texts |= fam_texts
        languages |= fam_languages
        if len(fam_speakers) < int(design_cfg["min_speakers"]):
            problems.append(
                f"family {family}: {len(fam_speakers)} speakers < required "
                f"{design_cfg['min_speakers']}"
            )
        if len(fam_texts) < int(design_cfg["min_texts"]):
            problems.append(
                f"family {family}: {len(fam_texts)} texts < required {design_cfg['min_texts']}"
            )
        if len(fam_languages) < int(design_cfg["min_languages"]):
            problems.append(
                f"family {family}: {len(fam_languages)} languages < required "
                f"{design_cfg['min_languages']}"
            )

    for family in objective_families:
        n_items = len({o["item"] for o in observations_by_family.get(family, [])})
        if n_items < int(design_cfg["min_objective_utterances"]):
            problems.append(
                f"objective family {family}: {n_items} utterances < required "
                f"{design_cfg['min_objective_utterances']}"
            )

    return {
        "valid": not problems,
        "problems": problems,
        "n_listeners_kept": len(kept_listeners),
        "n_speakers": len(speakers),
        "n_texts": len(texts),
        "languages": sorted(languages),
        "required_axes": list(cfg.get("required_axes", [])),
    }


# --------------------------------------------------------------------------------------
# Demo corpus (selftest + onboarding new consumers)
# --------------------------------------------------------------------------------------

#  Two texts per canary axis so that every axis clears `min_obs_per_unit` and `min_units`
#  in the tail gate at the design's panel size. An axis carried by a single text cannot be
#  tail-tested; that is a corpus-design constraint, not a harness limitation.
_DEMO_AXES = {
    "t03": ("sibilants",),
    "t04": ("sibilants",),
    "t05": ("numbers",),
    "t06": ("numbers",),
    "t07": ("breaths",),
    "t08": ("breaths",),
    "t09": ("code_switching",),
    "t10": ("code_switching",),
    "t11": ("noisy_reference",),
    "t12": ("noisy_reference",),
    "t13": ("long_form",),
    "t14": ("long_form",),
}


def write_demo_manifest(
    path: Path,
    *,
    n_speakers: int = 8,
    n_texts: int = 16,
    audio_profile: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for s in range(n_speakers):
        speaker = f"spk{s + 1:02d}"
        for t in range(n_texts):
            text = f"t{t + 1:02d}"
            language = "en" if t % 2 == 0 else "zh"
            axes = list(_DEMO_AXES.get(text, ()))
            regime = "long" if "long_form" in axes else "short"
            for role, system in (
                ("reference", "natural"),
                ("incumbent", "q8_baseline"),
                ("candidate", "q4_mtp_depths_8_15"),
                ("anchor_low", "anchor_lp3500"),
            ):
                items.append(
                    {
                        "item_id": f"{speaker}_{text}_{role}",
                        "role": role,
                        "system": system,
                        "speaker_id": speaker,
                        "text_id": text,
                        "language": language,
                        "regime": regime,
                        "axes": axes,
                        "path": f"demo/{speaker}_{text}_{role}.wav",
                    }
                )
        items.append(
            {
                "item_id": f"{speaker}_foil",
                "role": "foil",
                "system": "q8_baseline",
                "speaker_id": speaker,
                "text_id": "t01",
                "language": "en",
                "regime": "short",
                "axes": [],
                "path": f"demo/{speaker}_foil.wav",
            }
        )
    if audio_profile is not None:
        # Real, tiny PCM fixture so selftests exercise the same file validation as
        # panels. Shared silence is not speech and is never an audio-quality claim.
        playback_path = path.with_name(f"{path.stem}-synthetic.wav")
        with wave.open(str(playback_path), "wb") as playback:
            playback.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            playback.writeframes(b"\x00\x00" * 160)
        playback_sha256 = _file_sha256(playback_path)
        for item in items:
            item["audio_profile"] = audio_profile
            item["path"] = playback_path.name
            item["sha256"] = playback_sha256
    payload = {
        "manifest_version": pr.SCHEMA_VERSION,
        "synthetic_stimuli": True,
        "comparison": {"incumbent": "q8_baseline", "candidate": "q4_mtp_depths_8_15"},
        "items": items,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def write_demo_objective(
    path: Path,
    *,
    seed: int,
    n_speakers: int = 12,
    n_texts: int = 20,
    wer_effect: float = 0.0,
    drift_effect: float = 0.0,
    audio_profile: dict[str, Any] | None = None,
) -> Path:
    """Objective (Tier-0) metrics over an independent, larger corpus than the panel hears.

    Automated scoring is cheap, so the nightly corpus is deliberately wider than the subset a
    human panel can sit through; the design validator checks each family's coverage separately
    so the wide objective corpus cannot vouch for a narrow panel.
    """
    import random

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for s in range(n_speakers):
        speaker = f"spk{s + 1:02d}"
        for t in range(n_texts):
            text = f"t{t + 1:02d}"
            language = "en" if t % 2 == 0 else "zh"
            axes = list(_DEMO_AXES.get(text, ()))
            regime = "long" if t >= n_texts - 4 else "short"
            if regime == "long":
                axes = sorted(set(axes) | {"long_form"})
            item_id = f"{speaker}_{text}"
            common = {
                "item_id": item_id,
                "speaker_id": speaker,
                "text_id": text,
                "language": language,
                "regime": regime,
                "axes": axes,
            }
            base_wer = abs(rng.gauss(0.030, 0.010))
            rows.append(
                {
                    "metric": "wer",
                    **common,
                    "incumbent": round(base_wer, 5),
                    "candidate": round(
                        max(0.0, base_wer + wer_effect + rng.gauss(0.0, 0.008)), 5
                    ),
                }
            )
            base_rs = abs(rng.gauss(0.004, 0.002))
            rows.append(
                {
                    "metric": "repeat_skip_rate",
                    **common,
                    "incumbent": round(base_rs, 5),
                    "candidate": round(max(0.0, base_rs + rng.gauss(0.0, 0.002)), 5),
                }
            )
            base_drift = abs(rng.gauss(0.05, 0.02))
            rows.append(
                {
                    "metric": "longform_drift",
                    **common,
                    "incumbent": round(base_drift, 5),
                    "candidate": round(
                        max(0.0, base_drift + drift_effect + rng.gauss(0.0, 0.015)), 5
                    ),
                }
            )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"schema_version": "1.0.0", "metrics": rows}
    if audio_profile is not None:
        payload["comparison"] = {"incumbent": "q8_baseline", "candidate": "q4_mtp_depths_8_15"}
        payload["audio_profiles"] = {"incumbent": audio_profile, "candidate": audio_profile}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# Sub-commands
# --------------------------------------------------------------------------------------


def cmd_plan(args: argparse.Namespace) -> int:
    margins = load_margins(args.margins)
    cfg = instance_config(margins, args.instance)
    manifest = pr.load_manifest(args.manifest)
    validate_manifest_audio(cfg, manifest)
    design = margins["design"]
    families = [f for f in cfg["families"] if margins["families"][f]["source"] == "panel"]
    plan = pr.build_trial_plan(
        manifest,
        instance=args.instance,
        families=families,
        n_listeners=args.listeners or int(design["recruit_target"]),
        trials_per_listener=args.trials or int(design["trials_per_listener_per_family"]),
        catch_trials_per_listener=int(design["catch_trials_per_listener"]),
        seed=args.seed,
        audio_profile=cfg.get("audio_profile"),
        profile_version=cfg.get("profile_version"),
    )
    paths = pr.write_plan(plan, args.out)
    print(
        json.dumps(
            {
                "instance": args.instance,
                "n_trials": len(plan.trials),
                "n_listeners": len(plan.listeners),
                **{k: str(v) for k, v in paths.items()},
            },
            indent=2,
        )
    )
    return EXIT_PASS


def cmd_simulate(args: argparse.Namespace) -> int:
    manifest = pr.load_manifest(args.manifest)
    plan_meta = json.loads((Path(args.plan) / "plan.json").read_text(encoding="utf-8"))
    key = pr.load_key(Path(args.plan) / "trials.key.json")
    trials = [
        pr.Trial(
            trial_id=t["trial_id"],
            listener_id=t["listener_id"],
            kind=t["kind"],
            family=t["family"],
            is_catch=t["is_catch"],
            speaker_id=t["speaker_id"],
            text_id=t["text_id"],
            language=t["language"],
            regime=t["regime"],
            axes=tuple(t["axes"]),
            reference_item=t["reference_item"],
            slots=t["slots"],
        )
        for t in key.values()
    ]
    plan = pr.TrialPlan(
        instance=plan_meta["instance"],
        seed=plan_meta["seed"],
        corpus_id=plan_meta["corpus_id"],
        incumbent=plan_meta["incumbent"],
        candidate=plan_meta["candidate"],
        listeners=plan_meta["listeners"],
        trials=trials,
        design=plan_meta["design"],
        audio_profile=plan_meta.get("audio_profile"),
        profile_version=plan_meta.get("profile_version"),
    )
    model = pr.SyntheticPanelModel(
        identity_effect=args.identity_effect,
        naturalness_effect=args.naturalness_effect,
        bad_listener_rate=args.bad_listener_rate,
        axis_penalty=json.loads(args.axis_penalty) if args.axis_penalty else {},
    )
    responses = pr.simulate_responses(plan, manifest, model, seed=args.seed)
    pr.write_responses(responses, args.out)
    print(json.dumps({"responses": str(args.out), "n": len(responses), "synthetic": True}, indent=2))
    return EXIT_PASS


def cmd_analyze(args: argparse.Namespace) -> int:
    margins = load_margins(args.margins)
    cfg = instance_config(margins, args.instance)
    manifest = pr.load_manifest(args.manifest)
    plan_meta = json.loads((Path(args.plan) / "plan.json").read_text(encoding="utf-8"))
    validate_manifest_audio(cfg, manifest)
    validate_plan_audio(cfg, args.instance, plan_meta)
    key = pr.load_key(Path(args.plan) / "trials.key.json")
    responses = pr.read_responses(args.responses)
    if plan_meta["corpus_id"] != manifest.corpus_id:
        raise pr.ProtocolError(
            "manifest does not match the corpus the plan was built from; refusing to analyse"
        )

    roles_by_item = {i.item_id: i.role for i in manifest.items}
    screening = pr.screen_listeners(
        responses,
        key,
        roles_by_item,
        catch_min_correct_rate=float(margins["screening"]["catch_min_correct_rate"]),
        hidden_ref_min_score=float(margins["screening"]["hidden_ref_min_score"]),
        hidden_ref_max_violation_rate=float(margins["screening"]["hidden_ref_max_violation_rate"]),
        anchor_max_score=float(margins["screening"]["anchor_max_score"]),
        anchor_max_violation_rate=float(margins["screening"]["anchor_max_violation_rate"]),
    )
    kept = {s.listener_id for s in screening.values() if s.kept}

    objective: dict[str, Any] = {}
    if args.objective:
        objective = json.loads(Path(args.objective).read_text(encoding="utf-8"))
        validate_objective_audio(cfg, manifest, objective)

    observations: dict[str, list[dict[str, Any]]] = {}
    for family in cfg["families"]:
        spec = margins["families"][family]
        if spec["source"] == "panel":
            observations[family] = _panel_observations(
                family, spec, key, responses, manifest, kept
            )
        else:
            if not objective:
                raise pr.ProtocolError(
                    f"instance {args.instance!r} requires objective family {family!r} but no "
                    "--objective metrics file was supplied"
                )
            observations[family] = _objective_observations(spec["metric"], objective)

    required_axes = list(cfg.get("required_axes", []))
    reports = {
        family: analyze_family(
            family,
            margins["families"][family],
            observations[family],
            stats_cfg=margins["statistics"],
            required_axes=required_axes,
            seed=args.seed,
        )
        for family in cfg["families"]
    }
    design = validate_design(
        margins, cfg, kept_listeners=kept, observations_by_family=observations
    )
    synthetic = any(r.get("synthetic") for r in responses)
    verdict = build_verdict(
        margins=margins,
        instance=args.instance,
        plan_meta=plan_meta,
        family_reports=reports,
        screening=screening,
        design=design,
        synthetic=synthetic,
    )
    if cfg.get("audio_profile") is not None and args.objective:
        verdict["objective_sha256"] = hashlib.sha256(Path(args.objective).read_bytes()).hexdigest()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": str(args.out), "overall": verdict["overall"], "bits": verdict["bits"]}, indent=2))
    return EXIT_PASS


def evaluate_gate(
    verdict: dict[str, Any], *, allow_synthetic: bool, allow_provisional: bool
) -> tuple[int, list[str]]:
    reasons: list[str] = []
    if verdict.get("synthetic_panel") and not allow_synthetic:
        reasons.append(
            "verdict came from a SYNTHETIC panel; it validates the pipeline, not the audio"
        )
    if (
        verdict.get("calibration_status") == "PROVISIONAL"
        and verdict.get("blocks_release")
        and not allow_provisional
    ):
        reasons.append(
            "margins are PROVISIONAL and this instance blocks release; freeze the margins first"
        )
    if reasons:
        return EXIT_INVALID, reasons

    overall = verdict.get("overall")
    failed = [name for name, state in verdict["bits"].items() if state == "fail"]
    unpowered = [name for name, state in verdict["bits"].items() if state == "insufficient_power"]
    if overall == "PASS":
        return EXIT_PASS, []
    if overall == "INVALID":
        return EXIT_INVALID, verdict["design"]["problems"]
    if failed:
        return EXIT_FAIL, [f"bit {name} = fail" for name in failed]
    return EXIT_INSUFFICIENT, [f"bit {name} = insufficient_power" for name in unpowered]


def cmd_gate(args: argparse.Namespace) -> int:
    verdict = json.loads(Path(args.verdict).read_text(encoding="utf-8"))
    code, reasons = evaluate_gate(
        verdict, allow_synthetic=args.allow_synthetic, allow_provisional=args.allow_provisional
    )
    print(
        json.dumps(
            {
                "instance": verdict.get("instance"),
                "overall": verdict.get("overall"),
                "bits": verdict.get("bits"),
                "exit_code": code,
                "reasons": reasons,
            },
            indent=2,
        )
    )
    return code


# --------------------------------------------------------------------------------------
# Selftest — the standing proof that this harness still bites
# --------------------------------------------------------------------------------------


def _run_scenario(
    workdir: Path,
    margins_path: Path,
    *,
    name: str,
    instance: str,
    analysis_instances: Sequence[str],
    listeners: int,
    trials: int,
    identity_effect: float,
    naturalness_effect: float,
    axis_penalty: dict[str, float],
    axis_penalty_mushra: dict[str, float],
    wer_effect: float,
    listener_sd_identity: float,
    seed: int,
) -> dict[str, Any]:
    root = workdir / name
    margins = load_margins(margins_path)
    cfg = instance_config(margins, instance)
    manifest_path = write_demo_manifest(
        root / "manifest.json", audio_profile=cfg.get("audio_profile")
    )
    manifest = pr.load_manifest(manifest_path)
    validate_manifest_audio(cfg, manifest)
    families = [f for f in cfg["families"] if margins["families"][f]["source"] == "panel"]

    plan = pr.build_trial_plan(
        manifest,
        instance=instance,
        families=families,
        n_listeners=listeners,
        trials_per_listener=trials,
        catch_trials_per_listener=int(margins["design"]["catch_trials_per_listener"]),
        seed=seed,
        audio_profile=cfg.get("audio_profile"),
        profile_version=cfg.get("profile_version"),
    )
    pr.write_plan(plan, root / "plan")
    model = pr.SyntheticPanelModel(
        identity_effect=identity_effect,
        naturalness_effect=naturalness_effect,
        axis_penalty=axis_penalty,
        axis_penalty_mushra=axis_penalty_mushra,
        listener_sd_identity=listener_sd_identity,
    )
    responses = pr.simulate_responses(plan, manifest, model, seed=seed + 1)
    pr.write_responses(responses, root / "responses.jsonl")
    objective_path = write_demo_objective(
        root / "objective.json", seed=seed + 2, wer_effect=wer_effect,
        audio_profile=cfg.get("audio_profile"),
    )

    verdicts: dict[str, Any] = {}
    for analysis_instance in analysis_instances:
        out = root / f"verdict.{analysis_instance}.json"
        cmd_analyze(
            argparse.Namespace(
                margins=margins_path,
                instance=analysis_instance,
                manifest=manifest_path,
                plan=root / "plan",
                responses=root / "responses.jsonl",
                objective=objective_path,
                out=out,
                seed=seed + 3,
            )
        )
        verdicts[analysis_instance] = json.loads(out.read_text(encoding="utf-8"))
    return verdicts


def cmd_selftest(args: argparse.Namespace) -> int:
    """Scenarios with predeclared expected verdicts, including telephony output.

    The point is not that the harness produces output; it is that the harness produces the
    RIGHT output when the ground truth is known — including refusing to decide when the panel
    is too small, and failing on a canary axis whose damage is invisible in the pooled mean.
    """
    workdir = Path(args.out)
    workdir.mkdir(parents=True, exist_ok=True)
    margins_path = Path(args.margins)
    design = load_margins(margins_path)["design"]
    # Recruit at the design's recruit_target so screening loss is absorbed exactly as a real
    # panel would absorb it; the design validator still demands panel_size_post_screen.
    full_listeners = int(design["recruit_target"])
    full_trials = int(design["trials_per_listener_per_family"])
    base = dict(
        listeners=full_listeners,
        trials=full_trials,
        identity_effect=0.0,
        naturalness_effect=0.0,
        axis_penalty={},
        axis_penalty_mushra={},
        wer_effect=0.0,
        listener_sd_identity=0.05,
    )

    scenarios: list[dict[str, Any]] = [
        {
            "name": "equivalent",
            "instance": "surgery_canary",
            "expect_overall": "PASS",
            "kwargs": {**base},
        },
        {
            "name": "equivalent_release_all_axes",
            "instance": "release",
            "expect_overall": "PASS",
            "kwargs": {**base},
        },
        {
            "name": "identity_degraded",
            "instance": "surgery_canary",
            "expect_overall": "FAIL",
            "expect_bit": ("identity_equivalence", "fail"),
            "kwargs": {**base, "identity_effect": -0.15},
        },
        {
            "name": "naturalness_degraded",
            "instance": "surgery_canary",
            "expect_overall": "FAIL",
            "expect_bit": ("naturalness_equivalence", "fail"),
            "kwargs": {**base, "naturalness_effect": 9.0},
        },
        {
            "name": "wer_regression",
            "instance": "surgery_canary",
            "expect_overall": "FAIL",
            "expect_bit": ("intelligibility_noninferiority", "fail"),
            "kwargs": {**base, "wer_effect": 0.02},
        },
        # A heterogeneous listener pool with a true effect of zero: the design is fully valid
        # and the point estimate sits on the centre, but the interval is too wide to declare
        # equivalence. The harness must say so rather than round a null result up to a pass.
        {
            "name": "underpowered",
            "instance": "surgery_canary",
            "expect_overall": "INSUFFICIENT_POWER",
            "expect_bit": ("identity_equivalence", "insufficient_power"),
            "kwargs": {**base, "listener_sd_identity": 0.30},
        },
        {
            "name": "canary_axis_only",
            "instance": "surgery_canary",
            "expect_overall": "FAIL",
            "expect_bit": ("tail_cvar_bound", "fail"),
            "kwargs": {**base, "axis_penalty": {"sibilants": 0.30}},
        },
        {
            "name": "telephony_equivalent",
            "instance": "telephony_mulaw_8khz",
            "expect_overall": "PASS",
            "kwargs": {**base},
        },
        {
            "name": "telephony_naturalness_degraded",
            "instance": "telephony_mulaw_8khz",
            "expect_overall": "FAIL",
            "expect_bit": ("naturalness_equivalence", "fail"),
            "kwargs": {**base, "naturalness_effect": 9.0},
        },
        {
            "name": "telephony_wer_regression",
            "instance": "telephony_mulaw_8khz",
            "expect_overall": "FAIL",
            "expect_bit": ("intelligibility_noninferiority", "fail"),
            "kwargs": {**base, "wer_effect": 0.02},
        },
        {
            "name": "telephony_underpowered",
            "instance": "telephony_mulaw_8khz",
            "expect_overall": "INSUFFICIENT_POWER",
            "expect_bit": ("intelligibility_noninferiority", "insufficient_power"),
            # At the declared boundary, an interval straddling +0.005 must remain
            # undecided instead of treating a near-boundary point estimate as a pass.
            "kwargs": {**base, "wer_effect": 0.005},
        },
    ]

    results: list[dict[str, Any]] = []
    ok = True
    for scenario in scenarios:
        instance = str(scenario["instance"])
        verdict = _run_scenario(
            workdir,
            margins_path,
            name=str(scenario["name"]),
            instance=instance,
            analysis_instances=[instance],
            seed=20260806,
            **scenario["kwargs"],
        )[instance]
        checks: list[str] = []
        passed = verdict["overall"] == scenario["expect_overall"]
        if not passed:
            checks.append(
                f"overall {verdict['overall']} != expected {scenario['expect_overall']}"
            )
        expect_bit = scenario.get("expect_bit")
        if expect_bit:
            bit, state = expect_bit
            if verdict["bits"].get(bit) != state:
                passed = False
                checks.append(f"bit {bit} = {verdict['bits'].get(bit)} != expected {state}")
        if not verdict["synthetic_panel"] or verdict["is_quality_claim"]:
            passed = False
            checks.append("synthetic scenario was incorrectly labelled as audio-quality evidence")
        code, _ = evaluate_gate(verdict, allow_synthetic=False, allow_provisional=False)
        if code != EXIT_INVALID:
            passed = False
            checks.append("gate accepted synthetic evidence without --allow-synthetic")
        ok = ok and passed
        results.append(
            {
                "scenario": scenario["name"],
                "instance": instance,
                "expected": scenario["expect_overall"],
                "observed": verdict["overall"],
                "bits": verdict["bits"],
                "ok": passed,
                "failures": checks,
            }
        )

    summary = {"selftest": "listening-harness", "all_ok": ok, "scenarios": results}
    (workdir / "selftest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return EXIT_PASS if ok else EXIT_FAIL


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    default_margins = Path(__file__).resolve().parent / "margins.toml"
    parser = argparse.ArgumentParser(prog="run_panel.py", description=__doc__)
    parser.add_argument("--margins", type=Path, default=default_margins)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="prepare matched phone-channel stimuli with the native ftts converter")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--instance", required=True)
    p.add_argument("--ftts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("plan", help="build a blinded trial plan")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--instance", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--listeners", type=int, default=0)
    p.add_argument("--trials", type=int, default=0)
    p.add_argument("--seed", type=int, default=20260806)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("simulate", help="drive the plan with a seeded synthetic panel")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--identity-effect", type=float, default=0.0)
    p.add_argument("--naturalness-effect", type=float, default=0.0)
    p.add_argument("--bad-listener-rate", type=float, default=0.0)
    p.add_argument("--axis-penalty", default="")
    p.add_argument("--seed", type=int, default=20260806)
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("analyze", help="produce the machine-readable verdict")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--instance", required=True)
    p.add_argument("--responses", type=Path, required=True)
    p.add_argument("--objective", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260806)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("gate", help="enforce the verdict (the release binding)")
    p.add_argument("--verdict", type=Path, required=True)
    p.add_argument("--allow-synthetic", action="store_true")
    p.add_argument("--allow-provisional", action="store_true")
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("selftest", help="prove the harness still detects degradation")
    p.add_argument("--out", type=Path, default=Path("target/listening-selftest"))
    p.set_defaults(func=cmd_selftest)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except pr.ProtocolError as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return EXIT_USAGE
    except (OSError, KeyError, ValueError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2), file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
