#!/usr/bin/env python3
"""Capture pinned upstream language-header structure using synthetic row markers.

No model weights or ML framework are loaded. The exact digest-verified upstream
Python header block executes against a deliberately narrow tensor facade: one
batch, uniform 1,024-wide rows, concatenation, slicing, expansion, and addition.
This captures token choice and row placement only, not model numerics or audio
quality. The Rust regression exercises the real checkpoint builder and prompt
assembler with equivalent synthetic parameters.

Run from a checkout with the pinned truth-pack source snapshot:
    python3 scripts/capture_prompt_language_headers.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PIN = "022e286b98fbec7e1e916cb940cdf532cd9f488e"
SOURCE_SHA256 = "25c42656bcf810f06ef6bc1839bd7083f3c8cfedac3a147c4060b4262b1c96a0"
CONFIG_PIN = "5d83992436eae1d760afd27aff78a71d676296fc"
CONFIG_SHA256 = "2e714c787c8edb98b05432685cddb634add2de4d4e645f653d68251ef72ba011"
HIDDEN = 1024
TEXT_ROW = 8.0
SPEAKER_ROW = 0.75
ROLE_IDS = (151644, 77091, 198)


def verified_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA256 {expected}, got {actual}")
    return data


def row_slice(key: tuple[slice, slice]) -> slice:
    batch, rows = key
    if batch != slice(None) or not isinstance(rows, slice):
        raise ValueError(f"unsupported structural tensor slice: {key!r}")
    return rows


@dataclass(frozen=True)
class TokenIds:
    values: tuple[int, ...]
    dtype: str = "int64"

    def __getitem__(self, key: tuple[slice, slice]) -> TokenIds:
        return TokenIds(self.values[row_slice(key)], self.dtype)


@dataclass(frozen=True)
class MarkerRows:
    """Every scalar represents all HIDDEN equal coordinates of one row."""

    values: tuple[float, ...]

    @property
    def shape(self) -> tuple[int, int, int]:
        return (1, len(self.values), HIDDEN)

    def __getitem__(self, key: tuple[slice, slice]) -> MarkerRows:
        return MarkerRows(self.values[row_slice(key)])

    def __add__(self, other: MarkerRows) -> MarkerRows:
        if self.shape != other.shape:
            raise ValueError("structural addition requires equal shapes")
        return MarkerRows(tuple(a + b for a, b in zip(self.values, other.values)))

    def chunk(self, chunks: int, dim: int) -> tuple[MarkerRows, ...]:
        if dim != 1 or chunks <= 0 or len(self.values) % chunks:
            raise ValueError("unsupported structural chunk")
        size = len(self.values) // chunks
        return tuple(
            MarkerRows(self.values[index * size : (index + 1) * size])
            for index in range(chunks)
        )

    def expand(self, batch: int, rows: int, hidden: int) -> MarkerRows:
        if batch != -1 or hidden != -1 or len(self.values) != 1 or rows < 0:
            raise ValueError("unsupported structural expansion")
        return MarkerRows(self.values * rows)

    def view(self, batch: int, rows: int, hidden: int) -> MarkerRows:
        if (batch, rows, hidden) != (1, 1, -1) or len(self.values) != 1:
            raise ValueError("unsupported structural speaker reshape")
        return self


class StructuralTensorOps:
    """Only the operations exercised by the pinned header block are supported."""

    @staticmethod
    def tensor(values: list[list[int]], *, device: str, dtype: str) -> TokenIds:
        if device != "synthetic-cpu" or dtype != "int64" or len(values) != 1:
            raise ValueError("unsupported structural token tensor")
        return TokenIds(tuple(values[0]), dtype)

    @staticmethod
    def cat(tensors: tuple[MarkerRows, ...] | list[MarkerRows], dim: int) -> MarkerRows:
        if dim != 1:
            raise ValueError("unsupported structural concatenation")
        return MarkerRows(tuple(value for tensor in tensors for value in tensor.values))


class SyntheticTalker:
    device = "synthetic-cpu"

    @staticmethod
    def get_input_embeddings():
        return lambda ids: MarkerRows(tuple(float(value) for value in ids.values))

    @staticmethod
    def get_text_embeddings():
        return lambda ids: ids

    @staticmethod
    def text_projection(ids: TokenIds) -> MarkerRows:
        return MarkerRows((TEXT_ROW,) * len(ids.values))


def capture(source_path: Path, config_path: Path) -> dict:
    source = verified_bytes(source_path, SOURCE_SHA256).decode("utf-8")
    config = json.loads(verified_bytes(config_path, CONFIG_SHA256))
    start_marker = "            assert language is not None\n"
    end_marker = (
        '            if voice_clone_prompt is not None and voice_clone_prompt["ref_code"] '
        'is not None and voice_clone_prompt["icl_mode"][index]:'
    )
    if source.count(start_marker) != 1 or source.count(end_marker) != 1:
        raise ValueError("pinned header extraction markers must be unique")
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    if end <= start:
        raise ValueError("invalid pinned header boundaries")
    branch = compile(textwrap.dedent(source[start:end]), str(source_path), "exec")
    model = SimpleNamespace(
        config=SimpleNamespace(
            **{
                **config,
                "talker_config": SimpleNamespace(**config["talker_config"]),
            }
        ),
        talker=SyntheticTalker(),
    )
    cases = []
    for language in ["auto", *config["talker_config"]["codec_language_id"]]:
        scope = {
            "self": model,
            "torch": StructuralTensorOps,
            "language": language,
            "speaker": None,
            "speaker_embed": MarkerRows((SPEAKER_ROW,)),
            "input_id": TokenIds(ROLE_IDS),
        }
        exec(branch, scope)
        codec_rows = scope["codec_input_emebdding"].values
        header_rows = scope["talker_input_embed"].values
        cases.append(
            {
                "language": language,
                "language_id": scope["language_id"],
                "codec_tag_ids": scope["codec_prefill_list"][0],
                "codec_prefill_rows": codec_rows,
                "common_header_rows": header_rows,
                "speaker_codec_index": codec_rows.index(SPEAKER_ROW),
                "speaker_independent_prefix_len": header_rows.index(TEXT_ROW + SPEAKER_ROW),
            }
        )
    return {
        "schema": 1,
        "capture_kind": "pinned-source-structural-synthetic-rows",
        "tensor_backend": "standard-library uniform row markers; no PyTorch",
        "scope": "token choice and header placement only; no model weights or audio quality claim",
        "source_pin": SOURCE_PIN,
        "source_sha256": SOURCE_SHA256,
        "source_lines": [source.count("\n", 0, start) + 1, source.count("\n", 0, end)],
        "config_pin": CONFIG_PIN,
        "config_sha256": CONFIG_SHA256,
        "hidden": HIDDEN,
        "text_row": TEXT_ROW,
        "speaker_row": SPEAKER_ROW,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "docs/truth-pack/snapshots/gh/qwen_tts/core/models/modeling_qwen3_tts.py",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "docs/truth-pack/snapshots/hf/config.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "crates/ftts-model-qwen/tests/fixtures/prompt_language_headers.json",
    )
    args = parser.parse_args()
    result = capture(args.source, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"captured {len(result['cases'])} language headers to {args.output}")


if __name__ == "__main__":
    main()
