#!/usr/bin/env python3
"""Model-free process regressions for the reference live/replay orchestrator."""

import json
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

DEMO = Path(__file__).with_name("talk_loop_demo.py")
FAKE_FTTS = """#!/usr/bin/env python3
import json
import os
import sys
import threading

mode = os.environ["FTTS_DEMO_TEST_MODE"]
pcm_path = sys.argv[sys.argv.index("--pcm-out") + 1]
pcm_offset = 0

def event(name, **fields):
    print(json.dumps(dict(event=name, context="demo", utterance=0, **fields)), flush=True)

event("session_start", pcm={"format":"s16le", "rate":24000, "channels":1})
for line in sys.stdin:
    request = json.loads(line)
    op = request["op"]
    with open(os.environ["FTTS_DEMO_TEST_OPS"], "a") as log:
        print(op, file=log)
    if op == "open":
        if "id" in request:
            event("ack", op=op, id=request["id"])
        event("context_open")
    elif op == "say":
        event("speak_start")
        with open(pcm_path, "r+b") as pcm:
            pcm.seek(pcm_offset)
            pcm.write(bytes(3840))
            pcm.flush()
        event("audio", byte_offset=pcm_offset, bytes=3840, frames=1, frame_index=0)
        pcm_offset += 3840
        if mode == "complete":
            event("speak_complete")
        elif mode == "noise":
            threading.Timer(0.25, lambda: event("speak_complete")).start()
    elif op == "cancel":
        if mode == "race":
            event("speak_complete")
            event("ack", op=op, id=request["id"], cancel_state="idle")
        else:
            if "id" in request:
                event("ack", op=op, id=request["id"], cancel_state="active")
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


FAKE_PCM_FTTS = """#!/usr/bin/env python3
import json
import sys

pcm_path = sys.argv[sys.argv.index("--pcm-out") + 1]
offset = 0
utterance = -1
frames = 0

def event(name, **fields):
    print(json.dumps(dict(event=name, context="demo", utterance=utterance, **fields)), flush=True)

def packet(byte):
    global offset, frames
    with open(pcm_path, "r+b") as pcm:
        pcm.seek(offset)
        pcm.write(byte * 3840)
        pcm.flush()
    event("audio", byte_offset=offset, bytes=3840, frames=1, frame_index=frames)
    offset += 3840
    frames += 1

event("session_start", pcm={"format":"s16le", "rate":24000, "channels":1})
for line in sys.stdin:
    request = json.loads(line)
    op = request["op"]
    if op == "open":
        event("context_open")
    elif op == "bad-voice":
        event("session_error", kind="input", message="voice is unavailable", remediation="choose another voice")
    elif op == "say":
        utterance += 1
        frames = 0
        event("speak_start")
        for _ in range(request.get("frames", 1)):
            packet(request.get("text", "A").encode("ascii")[:1])
        if not request.get("continue", False):
            event("speak_complete", frames=frames, audio_ms=frames * 80)
    elif op == "cancel":
        if request.get("report_state") and utterance < 0:
            event("ack", op=op, id=request["id"], cancel_state="buffered")
            continue
        # One in-flight native packet can finish after the caller cancels.
        packet(b"C")
        with open(pcm_path, "r+b") as pcm:
            pcm.seek(offset)
            pcm.write(b"D" * (3840 * 16))
            pcm.flush()
        event("speak_cancelled", spoken_text="heard", frames_delivered=frames)
    elif op == "shutdown":
        event("session_end")
        break
"""

FAKE_PLAYER = """
import os
from pathlib import Path
import sys
import time

path, mode = Path(sys.argv[1]), sys.argv[2]
path.with_suffix(".ready").write_text("ready")
if mode == "stall":
    while True:
        time.sleep(1)
with path.open("wb", buffering=0) as output:
    while True:
        data = os.read(0, 3840)
        if not data:
            break
        output.write(data)
if mode == "drain":
    time.sleep(0.2)
path.with_suffix(".done").write_text("done")
"""


@unittest.skipUnless(os.name == "posix", "the reference playback pipe runs on POSIX")
class PlaybackOwnership(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("talk_demo_playback_tests", DEMO)
        cls.demo = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.demo
        spec.loader.exec_module(cls.demo)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.binary = self.directory / "ftts"
        self.binary.write_text(FAKE_PCM_FTTS)
        self.binary.chmod(0o755)
        self.players = []
        self.outputs = []

    def start(self, modes=("read",), resident=False):
        def spawn_player(_talk):
            index = len(self.players)
            output = self.directory / f"player-{index}.pcm"
            player = subprocess.Popen(
                [sys.executable, "-c", FAKE_PLAYER, str(output), modes[min(index, len(modes) - 1)]],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            self.outputs.append(output)
            self.players.append(player)
            return player

        replacement = patch.object(self.demo.Talk, "_spawn_player", spawn_player)
        replacement.start()
        self.addCleanup(replacement.stop)
        self.addCleanup(lambda: [self.demo.Talk._stop_process(player) for player in self.players])
        talk = self.demo.Talk(str(self.binary), self.directory, True, resident=resident)
        self.addCleanup(talk.close)
        return talk

    def eventually(self, predicate):
        deadline = time.monotonic() + 4
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail("playback helper did not reach the expected state")
            time.sleep(0.01)

    def shutdown(self, talk):
        talk.send({"op": "shutdown"})
        talk.wait(lambda event: event["event"] == "session_end", timeout=4)
        talk.proc.wait(timeout=4)
        talk.close()

    def test_barge_in_kills_stalled_player_and_discards_late_committed_and_unannounced_pcm(self):
        talk = self.start(("stall", "read"))
        talk.send({"op": "say", "text": "A", "frames": 12, "continue": True})
        talk.wait(lambda event: event["event"] == "audio", timeout=4)
        self.eventually(lambda: self.outputs and self.outputs[0].with_suffix(".ready").exists())
        old = self.players[0]
        started = time.monotonic()
        talk.cancel_playback()
        self.assertLess(time.monotonic() - started, 2)
        self.assertIsNotNone(old.poll())
        talk.send({"op": "cancel"})
        receipt = talk.wait(lambda event: event["event"] == "speak_cancelled", timeout=4)
        self.assertEqual(receipt["_pcm_end"], 13 * talk.PCM_READ_BYTES)
        talk.settle_playback(receipt)
        talk.send({"op": "say", "text": "B"})
        talk.wait(lambda event: event["event"] == "speak_complete", timeout=4)
        self.eventually(lambda: len(self.outputs) == 2 and self.outputs[1].with_suffix(".done").exists())
        self.assertEqual(self.outputs[1].read_bytes(), b"B" * talk.PCM_READ_BYTES)
        self.assertGreater(talk.pcm_path.stat().st_size, receipt["_pcm_end"] + talk.PCM_READ_BYTES)
        self.shutdown(talk)

    def test_native_completion_keeps_playback_interruptible_without_another_cancel_receipt(self):
        talk = self.start(resident=True)
        talk.send({"op": "say", "text": "A", "frames": 100})
        terminal = talk.wait(lambda event: event["event"] == "speak_complete", timeout=4)
        self.eventually(lambda: self.outputs and self.outputs[0].exists())
        self.assertTrue(talk.playback_pending())
        self.assertIn("--resident", talk.proc.args)
        talk.cancel_playback()
        talk.settle_playback(terminal)
        self.assertFalse(talk.playback_pending())
        self.assertIsNotNone(self.players[0].poll())
        self.assertLess(self.outputs[0].stat().st_size, 100 * talk.PCM_READ_BYTES)
        talk.send({"op": "say", "text": "B"})
        talk.wait(lambda event: event["event"] == "speak_complete", timeout=4)
        self.shutdown(talk)
        self.assertEqual(self.outputs[1].read_bytes(), b"B" * talk.PCM_READ_BYTES)

    def test_normal_shutdown_drains_authorized_audio_after_tts_exits_and_preserves_old_files(self):
        old = self.directory / "session.pcm"
        old.write_bytes(b"previous private recording")
        talk = self.start(("drain",))
        self.assertNotEqual(talk.pcm_path, old)
        talk.send({"op": "say", "text": "A", "frames": 5})
        talk.wait(lambda event: event["event"] == "speak_complete", timeout=4)
        self.assertTrue(talk.playback_pending())
        self.shutdown(talk)
        self.assertEqual(self.outputs[0].read_bytes(), b"A" * (5 * talk.PCM_READ_BYTES))
        self.assertTrue(self.outputs[0].with_suffix(".done").exists())
        self.assertFalse(talk.playback_pending())
        self.assertFalse(talk._tail.is_alive())
        self.assertEqual(old.read_bytes(), b"previous private recording")

    def test_player_backpressure_is_bounded_and_reported(self):
        talk = self.start(("stall",))
        talk.PLAYBACK_STALL_SECONDS = 0.15
        # More than the OS pipe can retain. Read chunks and the time-based lead
        # remain fixed even though the producer already committed all this data.
        talk.send({"op": "say", "text": "A", "frames": 100})
        talk.wait(lambda event: event["event"] == "speak_complete", timeout=4)
        self.eventually(lambda: talk._background_error is not None)
        with self.assertRaisesRegex(RuntimeError, "stopped consuming PCM"):
            talk.playback_pending()
        self.eventually(lambda: self.players and self.players[0].poll() is not None)
        talk.close()

    def test_text_underrun_cannot_bank_unbounded_playback_credit(self):
        class AwaitingCredit(Exception):
            pass

        class PausingCondition(threading.Condition):
            def wait(self, timeout=None):
                raise AwaitingCredit

        class Pipe:
            @staticmethod
            def fileno():
                return 123

        class Player:
            stdin = Pipe()

            @staticmethod
            def poll():
                return None

        talk = self.demo.Talk.__new__(self.demo.Talk)
        talk._playback = PausingCondition()
        talk._closing = False
        talk._playback_paused = False
        talk._playback_generation = 0
        talk._pcm_offset = 0
        talk._player_tick = None
        talk._player_credit = talk.PCM_LEAD_BYTES
        talk.player = Player()
        clock, writes = [0.0], []

        def write(_fd, data):
            writes.append(bytes(data))
            return len(data)

        with patch.object(self.demo.time, "monotonic", lambda: clock[0]), \
                patch.object(self.demo.os, "write", write):
            for _ in range(2):
                talk._write_pcm(talk.player, 0, b"A" * talk.PCM_READ_BYTES)
            # A long text underrun refills only the two-frame lead. The third
            # resumed frame must wait even though ten seconds elapsed in silence.
            clock[0] = 10.0
            for _ in range(2):
                talk._write_pcm(talk.player, 0, b"B" * talk.PCM_READ_BYTES)
            with self.assertRaises(AwaitingCredit):
                talk._write_pcm(talk.player, 0, b"C" * talk.PCM_READ_BYTES)
        self.assertEqual(b"".join(writes), b"A" * talk.PCM_LEAD_BYTES + b"B" * talk.PCM_LEAD_BYTES)

    def test_buffered_cancel_resumes_only_after_the_reported_cancel_state(self):
        talk = self.start()
        talk.cancel_playback()
        with self.assertRaisesRegex(RuntimeError, "authoritative terminal fence"):
            talk.settle_buffered_cancel({"event": "ack", "_pcm_end": 0})
        talk.send({"op": "cancel", "id": "stop", "report_state": True})
        ack = talk.wait(lambda event: event.get("id") == "stop", timeout=4)
        self.assertEqual(ack["_pcm_end"], 0)
        talk.settle_buffered_cancel(ack)
        talk.send({"op": "say", "text": "B"})
        talk.wait(lambda event: event["event"] == "speak_complete", timeout=4)
        self.shutdown(talk)
        self.assertEqual(self.outputs[0].read_bytes(), b"B" * talk.PCM_READ_BYTES)

    def test_stalled_native_control_input_has_a_finite_write_deadline(self):
        self.binary.write_text(
            "#!/usr/bin/env python3\nimport json,time\n"
            "print(json.dumps({'event':'session_start','pcm':{'format':'s16le','rate':24000,'channels':1}}),flush=True)\n"
            "time.sleep(30)\n"
        )
        talk = self.start()
        talk.CONTROL_WRITE_SECONDS = 0.1
        started = time.monotonic()
        with self.assertRaisesRegex(TimeoutError, "stopped consuming control input"):
            talk.send({"op": "say", "text": "x" * (512 * 1024)})
        self.assertLess(time.monotonic() - started, 2)
        talk.close()
        self.assertIsNotNone(talk.proc.poll())

    def test_native_refusal_ends_setup_wait_immediately(self):
        talk = self.start()
        talk.send({"op": "bad-voice"})
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "voice is unavailable"):
            talk.wait(lambda event: event["event"] == "context_open", timeout=4)
        self.assertLess(time.monotonic() - started, 2)
        talk.close()


FAKE_STREAM_FTTS = r'''#!/usr/bin/env python3
import json, os, sys, time
pcm_path = sys.argv[sys.argv.index("--pcm-out") + 1]
offset, next_utterance, current, frames, refused = 0, 0, None, 0, False
def event(name, **fields):
    print(json.dumps(dict(event=name, context="demo", utterance=current, **fields)), flush=True)
def ack(op):
    if "id" in op:
        event("ack", id=op["id"], op=op["op"])
def complete():
    global current
    event("speak_complete", frames=frames)
    current = None
event("session_start", pcm={"format":"s16le", "rate":24000, "channels":1})
for line in sys.stdin:
    op = json.loads(line)
    with open(os.environ["FTTS_STREAM_OPS"], "a") as output:
        print(json.dumps(dict(operation=op, at=time.monotonic())), file=output)
    if op["op"] == "open":
        if current is not None:
            event("session_error", kind="busy", message="still speaking")
        else:
            ack(op)
            event("context_open")
    elif op["op"] == "say":
        if os.environ.get("FTTS_STREAM_BACKPRESSURE") and "Second sentence" in op["text"] and not refused:
            refused = True
            event("session_error", kind="backpressure", message="text feed is full")
            continue
        ack(op)
        if current is None:
            current, next_utterance, frames = next_utterance, next_utterance + 1, 0
            event("speak_start")
        with open(pcm_path, "r+b") as pcm:
            pcm.seek(offset)
            pcm.write(bytes(3840))
            pcm.flush()
        event("audio", byte_offset=offset, bytes=3840, frames=1, ttfa_ms=1)
        offset, frames = offset + 3840, frames + 1
        if not op.get("continue", False):
            complete()
    elif op["op"] == "flush":
        ack(op)
        complete()
    elif op["op"] == "cancel":
        if current is None:
            event("ack", id=op["id"], op="cancel", cancel_state="idle")
        else:
            event("ack", id=op["id"], op="cancel", cancel_state="active")
            event("speak_cancelled", spoken_text="heard", frames_delivered=frames)
            current = None
    elif op["op"] == "shutdown":
        event("session_end")
        break
'''

FAKE_AGENT = r'''import json, os, sys, time
raw = sys.stdin.read()
payload = json.loads(raw) if os.environ.get("AGENT_INPUT") != "user-text" else raw
path = os.environ["AGENT_CONTEXTS"]
with open(path, "a") as output:
    print(json.dumps(payload), file=output)
with open(path) as source:
    turn = len(source.readlines())
mode = os.environ["AGENT_MODE"]
if mode == "nonzero":
    print("intentional agent failure", file=sys.stderr, flush=True)
    sys.exit(7)
if mode == "empty":
    sys.exit(0)
if mode == "timeout":
    time.sleep(20)
elif mode == "stream" and turn == 1:
    print("Dr. Gray says hello. ", end="", flush=True)
    time.sleep(20)
    print("THIS MUST NEVER ENTER THE NEXT CONTEXT", flush=True)
elif mode == "stream":
    print("Second answer.", flush=True)
else:
    print("First sentence. Second sentence.", flush=True)
'''


class StreamingAgentConversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("talk_demo_agent_tests", DEMO)
        cls.demo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.demo)

    def run_agent(self, mode, events, *, legacy=False, backpressure=False, timeout=3):
        import shlex
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            binary, helper = directory / "ftts", directory / "agent.py"
            binary.write_text(FAKE_STREAM_FTTS)
            binary.chmod(0o755)
            helper.write_text(FAKE_AGENT)
            fixture, operations, contexts = directory / "input.ndjson", directory / "ops", directory / "contexts"
            fixture.write_text("".join(json.dumps(event) + "\n" for event in events))
            command = [sys.executable, str(DEMO), "--ftts", str(binary), "--resident",
                       "--session-dir", tmp, "--replay", str(fixture), "--llm-timeout-secs", str(timeout),
                       "--llm", "exec:" + shlex.join([sys.executable, str(helper)])]
            if legacy:
                command += ["--llm-input", "user-text"]
            started = time.monotonic()
            result = subprocess.run(command, env=dict(
                os.environ, FTTS_STREAM_OPS=str(operations), AGENT_CONTEXTS=str(contexts),
                AGENT_MODE=mode, AGENT_INPUT="user-text" if legacy else "conversation-json",
                FTTS_STREAM_BACKPRESSURE="1" if backpressure else "",
            ), text=True, capture_output=True, timeout=8)
            elapsed = time.monotonic() - started
            records = [json.loads(line) for line in result.stdout.splitlines()]
            ops = [json.loads(line) for line in operations.read_text().splitlines()] if operations.exists() else []
            prompts = [json.loads(line) for line in contexts.read_text().splitlines()] if contexts.exists() else []
            return result, records, ops, prompts, elapsed

    def test_streaming_agent_can_be_interrupted_while_waiting_and_next_context_is_truncated(self):
        result, rows, ops, prompts, elapsed = self.run_agent("stream", [
            {"event":"utterance_end", "ts":0, "text":"first user"},
            {"event":"speech_started", "ts":0.25},
            {"event":"transcript.partial", "ts":0.85, "text":"wait"},
            {"event":"utterance_end", "ts":0.95, "text":"next user"},
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(elapsed, 4, "the deliberately waiting helper must be cancelled")
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[0]["schema"], "ftts-talk-agent-v1")
        self.assertEqual(prompts[1]["messages"], [
            {"role":"user", "content":"first user"},
            {"role":"assistant", "content":"heard"},
            {"role":"user", "content":"next user"},
        ])
        self.assertEqual(prompts[1]["interrupted_assistant_turns"], [1])
        sent = [record["operation"] for record in ops]
        first_say = next(op for op in sent if op["op"] == "say")
        self.assertEqual(first_say["text"], "Dr. Gray says hello. ")
        self.assertIn("cancel", [op["op"] for op in sent])
        self.assertNotIn("THIS MUST NEVER", json.dumps(sent))
        self.assertTrue(any(row.get("turn") == "barge-in" for row in rows))

    def test_agent_failures_never_invent_a_fallback_reply(self):
        for mode in ("nonzero", "empty", "timeout"):
            with self.subTest(mode=mode):
                result, _, ops, _, elapsed = self.run_agent(mode, [
                    {"event":"utterance_end", "ts":0, "text":"a question"},
                ], timeout=0.2)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(row["operation"]["op"] == "say" for row in ops))
                self.assertNotIn("I did not catch that", result.stdout + result.stderr)
                self.assertLess(elapsed, 3)

    def test_backpressured_text_is_retried_with_same_id_without_loss(self):
        result, _, ops, prompts, _ = self.run_agent("reply", [
            {"event":"utterance_end", "ts":0, "text":"a question"},
        ], backpressure=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        repeated = [row["operation"] for row in ops if "Second sentence" in row["operation"].get("text", "")]
        self.assertEqual(len(repeated), 2)
        self.assertEqual(repeated[0], repeated[1])
        self.assertEqual(prompts[0]["messages"], [{"role":"user", "content":"a question"}])

    def test_legacy_user_text_input_is_an_explicit_choice(self):
        result, _, _, prompts, _ = self.run_agent("reply", [
            {"event":"utterance_end", "ts":0, "text":"literal $(not a shell command)"},
        ], legacy=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(prompts, ["literal $(not a shell command)"])

    def test_chunk_boundaries_preserve_abbreviations_decimals_and_partial_words(self):
        chunks = self.demo.SentenceChunks()
        self.assertEqual(chunks.feed("Dr. Gray paid 3."), [])
        self.assertEqual(chunks.feed("14, e.g. for Mr. Smith. Next"), ["Dr. Gray paid 3.14, e.g. for Mr. Smith. "])
        self.assertEqual(chunks.feed(" sentence."), [])
        self.assertEqual(chunks.finish(), ["Next sentence."])
        chunks = self.demo.SentenceChunks()
        self.assertEqual(chunks.feed("。！"), [])
        self.assertEqual(chunks.feed("你好。"), ["。！你好。"])

    def test_queued_capture_uses_previous_gate_interval(self):
        from types import SimpleNamespace
        args = SimpleNamespace(listen="capture", barge_in=False)
        conversation = self.demo.Conversation(args, None)
        conversation.closed_gates.append((10, 20))
        conversation.gate_open, conversation.gate_close = 30, float("inf")
        conversation.fw_event({"event":"speech_started"}, 15)
        conversation.fw_event({"event":"utterance_end", "text":"old speaker audio"}, 21)
        self.assertFalse(conversation.pending_users)
        self.assertEqual(conversation.gated_drops, 2)

    def conversation_with_pending_turn(self):
        from types import SimpleNamespace
        import queue

        class TalkState:
            def __init__(self):
                self.events, self.sent, self.settled = queue.Queue(), [], []
                self.paused = False
            def send(self, operation):
                self.sent.append(operation)
            def playback_pending(self):
                return False
            def cancel_playback(self):
                self.paused = True
            def settle_playback(self, event):
                self.settled.append(event)
                self.paused = False
            def settle_buffered_cancel(self, event):
                assert event["cancel_state"] in ("buffered", "idle") and "_pcm_end" in event
                self.settled.append(event)
                self.paused = False

        args = SimpleNamespace(listen=None, barge_in=False, voice="matt", gate_hangover_ms=150)
        talk = TalkState()
        conversation = self.demo.Conversation(args, talk)
        assistant = {"role":"assistant", "content":"unheard words"}
        conversation.history.append(assistant)
        turn = self.demo.ReplyTurn(0, "question", time.monotonic(), assistant)
        turn.agent_done, turn.say_time = True, time.monotonic()
        turn.submitted = "unheard words "
        conversation.active = turn
        return conversation, turn, talk

    def test_buffered_cancel_keeps_the_open_context_and_never_claims_spoken_text(self):
        conversation, turn, talk = self.conversation_with_pending_turn()
        conversation.interrupt()
        self.assertEqual(talk.sent, [{"op":"cancel", "context":"demo", "id":turn.cancel_id, "report_state":True}])
        fence = {"event":"ack", "op":"cancel", "id":turn.cancel_id,
                 "context":"demo", "cancel_state":"buffered", "_pcm_end":0}
        conversation._talk_event(fence)
        conversation.tick()
        self.assertIsNone(conversation.active)
        self.assertEqual(turn.assistant["content"], "")
        self.assertEqual(talk.settled, [fence])

    def test_cancel_ack_before_real_start_waits_for_actual_cancelled_receipt(self):
        conversation, turn, talk = self.conversation_with_pending_turn()
        conversation.interrupt()
        conversation._talk_event({"event":"ack", "op":"cancel", "id":turn.cancel_id,
                                  "context":"demo", "cancel_state":"active"})
        conversation._talk_event({"event":"speak_start", "context":"demo", "utterance":7})
        self.assertIsNone(turn.terminal)
        receipt = {"event":"speak_cancelled", "context":"demo", "utterance":7,
                   "spoken_text":"heard", "frames_delivered":1, "_pcm_end":3840}
        conversation._talk_event(receipt)
        conversation.tick()
        self.assertIsNone(conversation.active)
        self.assertEqual(turn.assistant["content"], "heard")
        self.assertEqual(talk.settled, [receipt])

    def test_interrupt_before_first_text_does_not_invent_a_playback_fence(self):
        conversation, turn, talk = self.conversation_with_pending_turn()
        turn.say_time = None
        conversation.interrupt()
        conversation.tick()
        self.assertEqual(talk.sent, [])
        self.assertEqual(talk.settled, [])
        self.assertFalse(talk.paused)
        self.assertIsNone(conversation.active)
        self.assertEqual(turn.assistant["content"], "")

    def test_silent_native_synthesis_has_a_finite_progress_deadline(self):
        conversation, turn, _ = self.conversation_with_pending_turn()
        turn.progress_at = time.monotonic() - 181
        with self.assertRaisesRegex(TimeoutError, "no speech progress"):
            conversation.tick()

    @unittest.skipUnless(os.name == "posix" and Path("/proc").is_dir(), "Linux process-state observation")
    def test_successful_agent_completion_reaps_its_owned_background_group(self):
        import shlex
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "child.pid"
            program = (
                "import subprocess,sys; from pathlib import Path; sys.stdin.read(); "
                "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)'],stdout=subprocess.DEVNULL); "
                f"Path({str(pid_path)!r}).write_text(str(child.pid)); print('Finished.',flush=True)"
            )
            reply = self.demo.AgentReply(shlex.join([sys.executable, "-c", program]), b"{}\n", timeout=3)
            try:
                events = []
                until = time.monotonic() + 4
                while time.monotonic() < until:
                    item = reply.poll()
                    if item:
                        events.append(item[0])
                        if item[0] in ("done", "error"):
                            break
                    time.sleep(0.01)
                self.assertIn("done", events)
                self.assertNotIn("error", events)
                self.assertTrue(reply.done.wait(timeout=2))
                status = Path("/proc") / pid_path.read_text() / "status"
                until = time.monotonic() + 1
                while status.exists() and "State:\tZ" not in status.read_text() and time.monotonic() < until:
                    time.sleep(0.01)
                self.assertTrue(not status.exists() or "State:\tZ" in status.read_text(),
                                "a completed wrapper must not leave a live child holding stderr")
            finally:
                reply.cancel()


if __name__ == "__main__":
    unittest.main()
