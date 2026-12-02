"""Telephony channel binding and provenance regressions (no audio-quality claims)."""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import unittest
from dataclasses import replace
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
