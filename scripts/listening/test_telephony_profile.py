"""Telephony channel binding and provenance regressions (no audio-quality claims)."""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import struct
import subprocess
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest import mock

import protocol as pr
import run_panel as panel


class TelephonyProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.margins_path = Path(__file__).with_name("margins.toml")
        cls.margins = panel.load_margins(cls.margins_path)
        cls.instance = "telephony_mulaw_8khz"
        cls.cfg = panel.instance_config(cls.margins, cls.instance)
        cls.audio = cls.cfg["audio_profile"]
        cls.root = Path(__file__).resolve().parents[2] / "target" / "listening-profile-tests"
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.manifest_path = panel.write_demo_manifest(
            cls.root / "manifest.json", audio_profile=cls.audio
        )
        cls.manifest = pr.load_manifest(cls.manifest_path)

    def _case_dir(self) -> Path:
        # Retain artifacts for inspection; repository instructions prohibit deletion.
        return Path(tempfile.mkdtemp(prefix="case-", dir=self.root))

    @staticmethod
    def _write_wav(
        path: Path, *, frames: int = 160, rate: int = 8000,
        channels: int = 1, width: int = 2, pcm: bytes | None = None,
    ) -> str:
        with path.open("xb") as stream, wave.open(stream, "wb") as playback:
            playback.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            playback.writeframes(pcm if pcm is not None else b"\x00" * frames * channels * width)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _input_case(self) -> tuple[Path, dict, argparse.Namespace]:
        root = self._case_dir()
        path = panel.write_demo_manifest(root / "input.json", n_speakers=1, n_texts=1)
        source = root / "source with spaces.wav"
        digest = self._write_wav(source, frames=513, rate=24000)
        payload = json.loads(path.read_text())
        payload["notes"] = {"purpose": "subprocess boundary fixture, not native conversion evidence"}
        for entry in payload["items"]:
            entry.update(path=source.name, sha256=digest, transcript="Fixture transcript.")
        payload["items"][0]["item_id"] = "unsafe/../../identifier with spaces"
        path.write_text(json.dumps(payload))
        args = argparse.Namespace(
            margins=self.margins_path, manifest=path, instance=self.instance,
            ftts=root / "ftts fixture", out=root / "prepared corpus",
        )
        return root, payload, args

    def _converter_boundary(self, command: list[str], **kwargs) -> subprocess.CompletedProcess:
        """Mock only the process boundary, using real files and known G.711 vectors.

        This tests orchestration and validation, not the native FIR or encoder.
        """
        self.assertFalse(kwargs["shell"])
        self.assertEqual(command[1], "prepare-telephony")
        source = Path(command[2])
        ulaw = Path(command[command.index("--ulaw-out") + 1])
        playback = Path(command[command.index("--wav-out") + 1])
        input_format = command[command.index("--input-format") + 1]
        if input_format == "mulaw-8khz":
            encoded = source.read_bytes()
        else:
            if not source.read_bytes().startswith(b"RIFF"):
                return subprocess.CompletedProcess(command, 1, "", "expected a PCM audio container")
            encoded = (bytes([0xFF, 0x7F, 0x00, 0x80, 0xCE, 0x4E]) * 29)[:171]
        valid = len(encoded)
        # Independently specified reconstruction vectors, including both zeros.
        vectors = {0xFF: 0, 0x7F: 0, 0x00: -32124, 0x80: 32124, 0xCE: 988, 0x4E: -988}
        pcm = b"".join(struct.pack("<h", vectors[value]) for value in encoded)
        padding = (-valid) % 160
        with ulaw.open("xb") as stream:
            stream.write(encoded + b"\xff" * padding)
        playback_sha256 = self._write_wav(playback, pcm=pcm)
        receipt = {
            "schema_version": 1, "audio_profile": dict(self.audio), "input_format": input_format,
            "source": {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
            "ulaw": {"path": str(ulaw), "sha256": hashlib.sha256(ulaw.read_bytes()).hexdigest(),
                     "bytes": valid + padding},
            "playback": {"path": str(playback), "sha256": playback_sha256, "samples": valid},
            "valid_samples": valid, "padding_samples": padding, "packets": (valid + padding) // 160,
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(receipt), "")

    def test_profile_reuses_predeclared_margins(self) -> None:
        self.assertEqual(self.cfg["families"], ["naturalness_mushra", "wer"])
        self.assertEqual(self.margins["families"]["naturalness_mushra"]["margin"], 5.0)
        self.assertEqual(self.margins["families"]["wer"]["margin"], 0.005)
        self.assertEqual(self.margins["policy_version"], "2026-08-06.1")
        self.assertEqual(
            self.audio,
            {"format": "mulaw-8khz", "rate": 8000, "channels": 1,
             "packet_samples": 160, "packet_bytes": 160, "packet_ms": 20},
        )
        panel.validate_manifest_audio(self.cfg, self.manifest)

    def test_session_start_pcm_descriptor_can_be_reused_unchanged(self) -> None:
        # Exact `TalkAudioFormat::Mulaw8Khz` session_start.pcm wire shape. A caller
        # can retain the negotiated format in both the stimulus and WER receipts.
        descriptor = {
            "format": "mulaw-8khz", "rate": 8000, "channels": 1,
            "packet_samples": 160, "packet_bytes": 160, "packet_ms": 20,
        }
        manifest = replace(
            self.manifest,
            items=tuple(replace(item, audio_profile=descriptor) for item in self.manifest.items),
        )
        panel.validate_manifest_audio(self.cfg, manifest)
        panel.validate_objective_audio(self.cfg, manifest, {
            "comparison": {"incumbent": manifest.incumbent, "candidate": manifest.candidate},
            "audio_profiles": {"incumbent": descriptor, "candidate": descriptor},
        })

    def test_every_role_requires_telephony_audio_including_reference_and_anchor(self) -> None:
        for role in ("candidate", "incumbent", "reference", "anchor_low", "foil"):
            index = next(i for i, item in enumerate(self.manifest.items) if item.role == role)
            for audio in (None, {**self.audio, "rate": 24000}):
                with self.subTest(role=role, audio=audio):
                    items = list(self.manifest.items)
                    items[index] = replace(items[index], audio_profile=audio)
                    with self.assertRaisesRegex(pr.ProtocolError, "audio_profile"):
                        panel.validate_manifest_audio(self.cfg, replace(self.manifest, items=tuple(items)))

    def test_profile_requires_exact_format_rate_channels_and_packet_shape(self) -> None:
        for key, value in (
            ("format", "s16le"), ("rate", 8000.0), ("channels", True),
            ("channels", 2), ("packet_samples", 159), ("packet_samples", 160.0),
            ("packet_bytes", 320), ("packet_ms", 40),
        ):
            with self.subTest(key=key, value=value):
                item = replace(self.manifest.items[0], audio_profile={**self.audio, key: value})
                with self.assertRaisesRegex(pr.ProtocolError, "audio_profile"):
                    panel.validate_manifest_audio(self.cfg, replace(self.manifest, items=(item,)))

    def test_processed_stimulus_hash_is_required(self) -> None:
        for digest in (None, "", "abc", "g" * 64):
            with self.subTest(digest=digest):
                item = replace(self.manifest.items[0], sha256=digest)
                with self.assertRaisesRegex(pr.ProtocolError, "SHA-256"):
                    panel.validate_manifest_audio(self.cfg, replace(self.manifest, items=(item,)))

    def test_system_identity_must_match_comparison(self) -> None:
        for role in ("incumbent", "candidate"):
            with self.subTest(role=role):
                item = next(i for i in self.manifest.items if i.role == role)
                with self.assertRaisesRegex(pr.ProtocolError, "comparison"):
                    panel.validate_manifest_audio(
                        self.cfg, replace(self.manifest, items=(replace(item, system="wrong-model"),))
                    )

    def test_objective_metadata_binds_both_systems(self) -> None:
        objective = {
            "comparison": {"incumbent": self.manifest.incumbent, "candidate": self.manifest.candidate},
            "audio_profiles": {"incumbent": self.audio, "candidate": self.audio},
        }
        panel.validate_objective_audio(self.cfg, self.manifest, objective)
        for role in ("incumbent", "candidate"):
            with self.subTest(role=role):
                changed = copy.deepcopy(objective)
                changed["audio_profiles"][role] = {**self.audio, "rate": 24000}
                with self.assertRaisesRegex(pr.ProtocolError, f"objective {role}"):
                    panel.validate_objective_audio(self.cfg, self.manifest, changed)
                changed = copy.deepcopy(objective)
                del changed["audio_profiles"][role]
                with self.assertRaisesRegex(pr.ProtocolError, "both"):
                    panel.validate_objective_audio(self.cfg, self.manifest, changed)
        with self.assertRaisesRegex(pr.ProtocolError, "comparison"):
            panel.validate_objective_audio(self.cfg, self.manifest, {**objective, "comparison": {}})

    def test_saved_plan_records_and_enforces_channel_and_profile_version(self) -> None:
        plan_dir = self.root / "plan"
        with contextlib.redirect_stdout(io.StringIO()):
            status = panel.cmd_plan(argparse.Namespace(
                margins=self.margins_path, instance=self.instance, manifest=self.manifest_path,
                listeners=32, trials=24, seed=20260806, out=plan_dir,
            ))
        self.assertEqual(status, panel.EXIT_PASS)
        meta = json.loads((plan_dir / "plan.json").read_text())
        self.assertEqual(meta["audio_profile"], self.audio)
        self.assertEqual(meta["profile_version"], self.cfg["profile_version"])
        panel.validate_plan_audio(self.cfg, self.instance, meta)
        for field, value in (
            ("audio_profile", None), ("profile_version", "obsolete"), ("instance", "release")
        ):
            with self.subTest(field=field), self.assertRaises(pr.ProtocolError):
                panel.validate_plan_audio(self.cfg, self.instance, {**meta, field: value})
        with self.assertRaisesRegex(pr.ProtocolError, "channel-specific"):
            panel.validate_plan_audio(self.margins["instances"]["release"], "release", meta)

    def test_channel_declaration_and_processed_hash_are_bound_to_corpus(self) -> None:
        original = json.loads(self.manifest_path.read_text())
        for field, value in (
            ("audio_profile", {**self.audio, "rate": 24000}),
            ("sha256", "0" * 64), ("system", "another-model"),
            ("preparation", {"source": {"sha256": "1" * 64}}),
        ):
            with self.subTest(field=field):
                changed = copy.deepcopy(original)
                changed["items"][0][field] = value
                path = self.root / f"changed-{field}.json"
                path.write_text(json.dumps(changed))
                self.assertNotEqual(pr.load_manifest(path).corpus_id, self.manifest.corpus_id)

    def test_legacy_instances_still_accept_untagged_stimuli(self) -> None:
        path = panel.write_demo_manifest(self.root / "legacy.json")
        legacy = pr.load_manifest(path)
        panel.validate_manifest_audio(self.margins["instances"]["release"], legacy)
        with self.assertRaisesRegex(pr.ProtocolError, "audio_profile"):
            panel.validate_manifest_audio(self.cfg, legacy)

    def test_playback_requires_existing_audio_and_actual_hash(self) -> None:
        item = self.manifest.items[0]
        for changed, message in (
            (replace(item, sha256="0" * 64), "SHA-256 mismatch"),
            (replace(item, path="missing-playback.wav"), "cannot read"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(pr.ProtocolError, message):
                panel.validate_manifest_audio(self.cfg, replace(self.manifest, items=(changed,)))

    def test_playback_rejects_fullband_stereo_wrong_width_and_truncation(self) -> None:
        root = self._case_dir()
        for name, settings in (
            ("fullband", {"rate": 24000}), ("stereo", {"channels": 2}),
            ("8bit", {"width": 1}), ("empty", {"frames": 0}),
        ):
            path = root / f"{name}.wav"
            digest = self._write_wav(path, **settings)
            item = replace(self.manifest.items[0], path=str(path), sha256=digest)
            with self.subTest(name=name), self.assertRaises(pr.ProtocolError):
                panel.validate_manifest_audio(self.cfg, replace(self.manifest, items=(item,)))
        path = root / "truncated.wav"
        original = (self.manifest.base_dir / self.manifest.items[0].path).read_bytes()
        path.write_bytes(original[:-1])
        item = replace(self.manifest.items[0], path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with self.assertRaisesRegex(pr.ProtocolError, "truncated"):
            panel.validate_manifest_audio(self.cfg, replace(self.manifest, items=(item,)))

    def test_playback_requires_actual_mulaw_reconstruction_levels(self) -> None:
        root = self._case_dir()
        for name, samples in (("decoded", (0, 8, -8)), ("uncompanded", (0, 1, -8))):
            path = root / f"{name}.wav"
            digest = self._write_wav(path, pcm=struct.pack("<3h", *samples))
            item = replace(self.manifest.items[0], path=str(path), sha256=digest)
            manifest = replace(self.manifest, items=(item,))
            if name == "decoded":
                panel.validate_manifest_audio(self.cfg, manifest)
            else:
                with self.assertRaisesRegex(pr.ProtocolError, "reconstruction levels"):
                    panel.validate_manifest_audio(self.cfg, manifest)

    def test_plan_and_analyze_recheck_files_after_planning(self) -> None:
        root = self._case_dir()
        manifest_path = panel.write_demo_manifest(root / "manifest.json", audio_profile=self.audio)
        args = argparse.Namespace(
            margins=self.margins_path, instance=self.instance, manifest=manifest_path,
            listeners=32, trials=24, seed=20260806, out=root / "plan",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(panel.cmd_plan(args), panel.EXIT_PASS)
        manifest = pr.load_manifest(manifest_path)
        with (manifest.base_dir / manifest.items[0].path).open("r+b") as stream:
            stream.seek(44)
            stream.write(b"\x01")
        with self.assertRaisesRegex(pr.ProtocolError, "SHA-256 mismatch"):
            panel.cmd_plan(args)
        with self.assertRaisesRegex(pr.ProtocolError, "SHA-256 mismatch"):
            panel.cmd_analyze(argparse.Namespace(
                margins=self.margins_path, instance=self.instance, manifest=manifest_path,
                plan=args.out, responses=root / "responses.jsonl", objective=None,
                out=root / "verdict.json", seed=20260806,
            ))

    def test_prepare_all_roles_preserves_metadata_and_verifies_real_artifacts(self) -> None:
        _, original, args = self._input_case()
        with mock.patch.object(panel.subprocess, "run", side_effect=self._converter_boundary) as converter:
            with contextlib.redirect_stdout(io.StringIO()):
                status = panel.main([
                    "prepare", "--manifest", str(args.manifest), "--instance", args.instance,
                    "--ftts", str(args.ftts), "--out", str(args.out),
                ])
        self.assertEqual(status, panel.EXIT_PASS)
        self.assertEqual(converter.call_count, 5)
        path = args.out / "manifest.json"
        prepared = json.loads(path.read_text())
        self.assertEqual(prepared["comparison"], original["comparison"])
        self.assertEqual(prepared["notes"], original["notes"])
        self.assertEqual(prepared["preparation"]["source_manifest"]["sha256"], hashlib.sha256(args.manifest.read_bytes()).hexdigest())
        for before, after in zip(original["items"], prepared["items"], strict=True):
            for field in ("item_id", "role", "system", "speaker_id", "text_id", "axes", "transcript"):
                self.assertEqual(after[field], before[field])
            self.assertFalse(Path(after["path"]).is_absolute())
            self.assertEqual(len(Path(after["path"]).parts), 1)
            self.assertEqual(after["audio_profile"], self.audio)
            self.assertEqual(after["preparation"]["valid_samples"], 171)
            self.assertEqual(after["preparation"]["padding_samples"], 149)
            for part in ("source", "ulaw", "playback"):
                self.assertFalse(Path(after["preparation"][part]["path"]).is_absolute())
        panel.validate_manifest_audio(self.cfg, pr.load_manifest(path))

    def test_prepare_preflights_all_output_collisions_without_overwrite(self) -> None:
        for collision in ("manifest", "later_wav"):
            with self.subTest(collision=collision):
                _, payload, args = self._input_case()
                args.out.mkdir()
                name = "manifest.json" if collision == "manifest" else (
                    f"00003-{hashlib.sha256(payload['items'][3]['item_id'].encode()).hexdigest()[:16]}.wav"
                )
                existing = args.out / name
                existing.write_bytes(b"retain this file")
                with mock.patch.object(panel.subprocess, "run") as converter:
                    with self.assertRaisesRegex(pr.ProtocolError, "overwrite"):
                        panel.cmd_prepare(args)
                    converter.assert_not_called()
                self.assertEqual(existing.read_bytes(), b"retain this file")
                self.assertEqual(list(args.out.iterdir()), [existing])

    def test_prepare_rejects_channel_tagged_inputs_and_missing_sources(self) -> None:
        for defect, message in (("profile", "second codec pass"), ("missing", "cannot read"), ("hash", "SHA-256 mismatch")):
            with self.subTest(defect=defect):
                _, payload, args = self._input_case()
                item = payload["items"][-1]
                if defect == "profile":
                    item["audio_profile"] = self.audio
                elif defect == "missing":
                    item["path"] = "nonexistent.wav"
                else:
                    item["sha256"] = "0" * 64
                args.manifest.write_text(json.dumps(payload))
                with mock.patch.object(panel.subprocess, "run") as converter:
                    with self.assertRaisesRegex(pr.ProtocolError, message):
                        panel.cmd_prepare(args)
                    converter.assert_not_called()
                self.assertFalse(args.out.exists())

    def test_prepare_explicit_raw_capture_preserves_encoded_bytes(self) -> None:
        root, payload, args = self._input_case()
        raw_path = root / "captured.ulaw"
        raw_path.write_bytes(bytes([0xFF, 0x00, 0x80, 0x7F]) * 40)
        payload["items"][0].update(
            path=raw_path.name, sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(), input_format="mulaw-8khz",
        )
        args.manifest.write_text(json.dumps(payload))
        with mock.patch.object(panel.subprocess, "run", side_effect=self._converter_boundary):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(panel.cmd_prepare(args), panel.EXIT_PASS)
        manifest = pr.load_manifest(args.out / "manifest.json")
        panel.validate_manifest_audio(self.cfg, manifest)
        receipt = manifest.items[0].preparation
        self.assertEqual(receipt["input_format"], "mulaw-8khz")
        self.assertEqual(receipt["valid_samples"], 160)
        self.assertEqual(receipt["padding_samples"], 0)
        self.assertEqual((args.out / receipt["ulaw"]["path"]).read_bytes(), raw_path.read_bytes())
        self.assertNotIn("input_format", json.loads((args.out / "manifest.json").read_text())["items"][0])

    def test_prepare_raw_input_requires_explicit_format_and_whole_packets(self) -> None:
        for size, explicit in ((0, True), (159, True), (160, False)):
            with self.subTest(size=size, explicit=explicit):
                root, payload, args = self._input_case()
                raw = root / "raw.ulaw"
                raw.write_bytes(b"\xff" * size)
                payload["items"][0].update(path=raw.name, sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
                if explicit:
                    payload["items"][0]["input_format"] = "mulaw-8khz"
                args.manifest.write_text(json.dumps(payload))
                with mock.patch.object(panel.subprocess, "run", side_effect=self._converter_boundary) as converter:
                    with self.assertRaisesRegex(pr.ProtocolError, "whole|PCM audio container"):
                        panel.cmd_prepare(args)
                    self.assertEqual(converter.call_count, 0 if explicit else 1)
                self.assertFalse((args.out / "manifest.json").exists())

    def test_prepare_rejects_forged_native_receipts(self) -> None:
        for defect in ("source_hash", "playback_hash", "schema", "counts"):
            with self.subTest(defect=defect):
                _, _, args = self._input_case()

                def forged(command, **kwargs):
                    result = self._converter_boundary(command, **kwargs)
                    receipt = json.loads(result.stdout)
                    if defect == "source_hash":
                        receipt["source"]["sha256"] = "0" * 64
                    elif defect == "playback_hash":
                        receipt["playback"]["sha256"] = "0" * 64
                    elif defect == "schema":
                        receipt["schema_version"] = True
                    else:
                        receipt["valid_samples"] += 1
                    return subprocess.CompletedProcess(command, 0, json.dumps(receipt), "")

                with mock.patch.object(panel.subprocess, "run", side_effect=forged):
                    with self.assertRaises(pr.ProtocolError):
                        panel.cmd_prepare(args)
                self.assertFalse((args.out / "manifest.json").exists())

    def test_prepare_rejects_wrong_decoding_and_non_silence_padding(self) -> None:
        for defect, message in (("playback", "decoded mu-law"), ("ulaw", "padding")):
            with self.subTest(defect=defect):
                _, _, args = self._input_case()

                def corrupted(command, **kwargs):
                    result = self._converter_boundary(command, **kwargs)
                    receipt = json.loads(result.stdout)
                    path = Path(receipt[defect]["path"])
                    with path.open("r+b") as stream:
                        if defect == "playback":
                            # A different valid reconstruction level passes the
                            # general codec check but must fail raw-byte binding.
                            stream.seek(-2, 2)
                            stream.write(b"\x00\x00")
                        else:
                            stream.seek(-1, 2)
                            stream.write(b"\x01")
                    receipt[defect]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    return subprocess.CompletedProcess(command, 0, json.dumps(receipt), "")

                with mock.patch.object(panel.subprocess, "run", side_effect=corrupted):
                    with self.assertRaisesRegex(pr.ProtocolError, message):
                        panel.cmd_prepare(args)
                self.assertFalse((args.out / "manifest.json").exists())

    def test_prepared_manifest_rechecks_raw_artifacts_at_plan_time(self) -> None:
        _, _, args = self._input_case()
        with mock.patch.object(panel.subprocess, "run", side_effect=self._converter_boundary):
            with contextlib.redirect_stdout(io.StringIO()):
                panel.cmd_prepare(args)
        manifest = pr.load_manifest(args.out / "manifest.json")
        raw = args.out / manifest.items[0].preparation["ulaw"]["path"]
        with raw.open("r+b") as stream:
            stream.write(b"\x00")
        with self.assertRaisesRegex(pr.ProtocolError, "SHA-256 mismatch"):
            panel.validate_manifest_audio(self.cfg, manifest)


if __name__ == "__main__":
    unittest.main()
