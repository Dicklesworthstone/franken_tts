#!/usr/bin/env python3
"""Model-free process regressions for the reference live/replay orchestrator."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

DEMO = Path(__file__).with_name("talk_loop_demo.py")
FAKE_FTTS = """#!/usr/bin/env python3
import json
import os
import sys
import threading

mode = os.environ["FTTS_DEMO_TEST_MODE"]

def event(name, **fields):
    print(json.dumps(dict(event=name, context="demo", utterance=0, **fields)), flush=True)

event("session_start")
for line in sys.stdin:
    op = json.loads(line)["op"]
    with open(os.environ["FTTS_DEMO_TEST_OPS"], "a") as log:
        print(op, file=log)
    if op == "open":
        event("context_open")
    elif op == "say":
        event("speak_start")
        event("audio")
        if mode == "complete":
            event("speak_complete")
        elif mode == "noise":
            threading.Timer(0.25, lambda: event("speak_complete")).start()
    elif op == "cancel":
        if mode == "race":
            event("speak_complete")
            event("session_error", kind="idle")
        else:
            event("speak_cancelled", spoken_text="heard", frames_delivered=1)
    elif op == "shutdown":
        event("session_end")
        break
"""


class BargeInReplay(unittest.TestCase):
    def run_session(self, mode, evidence_at):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            binary = directory / "ftts"
            binary.write_text(FAKE_FTTS)
            binary.chmod(0o755)
            trace = directory / "ops"
            fixture = directory / "input.ndjson"
            events = [
                {"event": "speech_started", "ts": 0},
                {"event": "transcript.partial", "ts": evidence_at, "text": "wait"},
            ]
            fixture.write_text("".join(json.dumps(event) + "\n" for event in events))
            result = subprocess.run(
                [sys.executable, str(DEMO), "--ftts", str(binary), "--preamble", "a long answer",
                 "--session-dir", tmp, "--replay", str(fixture)],
                env=dict(os.environ, FTTS_DEMO_TEST_MODE=mode, FTTS_DEMO_TEST_OPS=str(trace)),
                check=True, timeout=10, text=True, capture_output=True,
            )
            return trace.read_text().splitlines(), [
                json.loads(line) for line in result.stdout.splitlines()
            ]

    def test_noise_and_already_complete_reply_do_not_cancel(self):
        for mode, delay in [("noise", 0.02), ("complete", 0.55)]:
            with self.subTest(mode=mode):
                ops, _ = self.run_session(mode, delay)
                self.assertEqual(ops, ["open", "say", "shutdown"])

    def test_confirmed_speech_settles_the_actual_terminal_receipt(self):
        for mode in ("interrupt", "race"):
            with self.subTest(mode=mode):
                ops, output = self.run_session(mode, 0.55)
                self.assertEqual(ops, ["open", "say", "cancel", "shutdown"])
                receipts = [row for row in output if row.get("turn") == "barge-in"]
                expected = [{"turn": "barge-in", "spoken_upper_bound": "heard",
                             "frames_delivered": 1}] if mode == "interrupt" else []
                self.assertEqual(receipts, expected)


if __name__ == "__main__":
    unittest.main()
