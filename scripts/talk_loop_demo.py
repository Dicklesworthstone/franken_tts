#!/usr/bin/env python3
"""The reference conversation loop (bead frankentts-4ie8): documentation that executes.

Wires transcripts -> LLM -> `ftts talk` -> speaker into one spoken exchange and logs a
per-turn latency breakdown. Two input modes:

  --replay <fixture.ndjson>   franken_whisper replay fixture (the four in
                              crates/ftts-conformance/tests/fixtures/franken_whisper_replay/),
                              played on its own timeline. THE default proof mode: it needs
                              no microphone, no AEC, and no live fw build.
  --listen '<command>'        LIVE mode: spawn the command (an `fw robot listen ...`
                              invocation, schema 1.1.0) and consume its NDJSON events from
                              stdout. Default policy is ARM 2 of the AEC spike (bead
                              frankentts-8s0y): the mic is GATED while the agent speaks
                              (plus --gate-hangover-ms), so the loop cannot trigger on its
                              own output — deterministic, but no barge-in. Pass --barge-in
                              only when the capture side runs through a proven echo
                              canceller (VoiceProcessingIO, spike arm 1); it re-enables
                              cancel-on-speech_started exactly as in replay mode.

The LLM is canned by default (--llm canned): deterministic replies, so the latency table
measures OUR loop, not a model's mood. Playback is optional (--play), via the first
available raw-PCM player; each run saves audio to a fresh --session-dir/session-*.pcm.

--llm 'exec:<trusted shell command>' streams a real agent. By default stdin is one
JSON object followed by newline and EOF:
  {"schema":"ftts-talk-agent-v1","messages":[{"role":"user","content":"..."}],
   "interrupted_assistant_turns":[]}
Messages contain conversation history, including the latest user turn. Interrupted
assistant message indexes identify prefixes that are UPPER BOUNDS on delivered
speech, not physical hearing. Stdout must contain only raw UTF-8 reply text, flushed
as it is generated; diagnostics belong on stderr. --llm-input user-text explicitly
selects the old, stateless stdin contract. Commands are trusted shell programs;
transcript content is passed only through stdin, never interpolated into the shell.

This is a REFERENCE, deliberately small: an agent building a real orchestrator should
read it top to bottom. ftts's product surface ends at the talk protocol; nothing here is
product code.

Barge-in rule (from the seam contract): fw's `speech_started` arriving while the agent
is speaking arms interruption. A nonempty transcript update at least 0.5 s later confirms
it; an endpoint or a completed assistant reply disarms it. The truncation receipt's
spoken_text (an UPPER BOUND for file-delivered PCM; the player may have played less)
rewrites the assistant turn before the next agent invocation.

Latency stamps per turn (NDJSON on stdout, aggregate table on exit):
  t_endpoint      the fixture's utterance_end (user stopped speaking)
  t_llm_first     first nonblank agent text (simulated only with --llm canned)
  t_say_sent      first say op written to ftts
  t_first_audio   first `audio` event for that reply
  voice_to_voice  t_first_audio - t_endpoint
"""

import argparse
import codecs
from collections import deque
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "crates/ftts-conformance/tests/fixtures/franken_whisper_replay"

CANNED_REPLIES = [
    "Sure — the build finished, and all of the tests passed on the first try.",
    "That part is done as well; the next step would be wiring the demo end to end.",
    "Understood. I will stop there and wait for your go-ahead.",
]


def log(obj):
    print(json.dumps(obj), flush=True)


class Talk:
    """A live `ftts talk` session: ops in, events out, PCM to a file (or player)."""

    PCM_BYTES_PER_SECOND = 24_000 * 2
    PCM_READ_BYTES = 1_920 * 2  # one 80 ms model frame
    PCM_LEAD_BYTES = PCM_READ_BYTES * 2
    PLAYBACK_STALL_SECONDS = 5.0
    CONTROL_WRITE_SECONDS = 5.0
    IO_POLL_SECONDS = 0.02

    def __init__(self, ftts: str, session_dir: Path, play: bool, resident: bool = False):
        session_dir.mkdir(parents=True, exist_ok=True)
        # The native sink does not truncate existing files. A new path prevents a
        # shorter rerun from leaving an old recording's tail in the saved audio.
        with tempfile.NamedTemporaryFile(prefix="session-", suffix=".pcm",
                                         dir=session_dir, delete=False) as pcm:
            self.pcm_path = Path(pcm.name)
        self.events = queue.Queue(maxsize=256)
        self._playback = threading.Condition()
        self._playback_enabled = play
        self._playback_paused = False
        self._playback_generation = 0
        self._pcm_offset = 0
        self._pcm_available = 0
        self._pcm_fences = deque()
        self._player_tick = None
        self._player_credit = self.PCM_LEAD_BYTES
        self.player = None
        self._closing = False
        self._session_ended = False
        self._background_error = None
        command = [ftts, "talk", "--pcm-out", str(self.pcm_path)]
        if resident:
            command.append("--resident")
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
        except Exception:
            self._stop_process(self.proc)
            raise
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        self._tail = threading.Thread(target=self._pump_pcm, daemon=True)
        if play:
            self._tail.start()
        try:
            self.wait(lambda e: e["event"] == "session_start")
            log({"session_pcm": str(self.pcm_path), "playback_requested": play})
        except BaseException:
            self.close()
            raise

    def _spawn_player(self):
        # The writer also paces input with a two-frame lead. Actual device latency
        # is not inferred from these buffers or from the native audio event.
        candidates = [
            ["play", "-q", "--buffer", "4096", "-t", "raw", "-r", "24000", "-e", "signed", "-b", "16", "-c", "1", "-"],
            ["ffplay", "-loglevel", "quiet", "-autoexit", "-nodisp", "-f", "s16le", "-ar", "24000", "-i", "-"],
        ]
        for cmd in candidates:
            if shutil.which(cmd[0]):
                return subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=0,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log({"note": "no raw-PCM player found (sox `play` or ffplay); audio was not played",
             "pcm_path": str(self.pcm_path)})
        return None

    @staticmethod
    def _stop_process(process):
        if process is None:
            return
        if process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=0.5)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=0.5)
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()

    def _record_pcm(self, event):
        with self._playback:
            kind = event.get("event")
            if kind == "session_start":
                if event.get("pcm") != {"format": "s16le", "rate": 24_000, "channels": 1}:
                    raise RuntimeError("the demo requires mono 24 kHz s16le PCM")
            elif kind == "audio":
                offset, count = event.get("byte_offset"), event.get("bytes")
                if (type(offset) is not int or type(count) is not int
                        or offset != self._pcm_available or count <= 0 or count % 2):
                    raise RuntimeError("invalid or non-contiguous talk PCM range")
                # Authorize only fully committed event ranges, never the file's
                # current size: it may already contain a later utterance's audio.
                self._pcm_available = offset + count
            elif kind == "context_open":
                # Reopening a context proves no native utterance remains. The
                # orchestrator uses this only to settle a buffered-only cancel.
                event["_pcm_end"] = self._pcm_available
            elif kind in ("speak_complete", "speak_cancelled", "session_end"):
                # Private orchestration metadata, not a change to ftts's schema.
                # The terminal's snapshot stays valid if later events arrive.
                event["_pcm_end"] = self._pcm_available
                if self._playback_enabled:
                    if len(self._pcm_fences) >= 16:
                        raise RuntimeError("too many utterances are awaiting playback")
                    self._pcm_fences.append(self._pcm_available)
                if kind == "session_end":
                    self._session_ended = True
            self._playback.notify_all()

    def _write_pcm(self, player, generation, chunk):
        remaining = memoryview(chunk)
        deadline = (time.monotonic() + self.PLAYBACK_STALL_SECONDS
                    + len(chunk) / self.PCM_BYTES_PER_SECOND)
        while remaining:
            with self._playback:
                if (self._closing or self._playback_paused
                        or generation != self._playback_generation or self.player is not player):
                    return
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError("audio player stopped consuming PCM")
                if player.poll() is not None:
                    raise RuntimeError("audio player exited before consuming its PCM")
                if self._player_tick is not None:
                    self._player_credit = min(
                        self.PCM_LEAD_BYTES,
                        self._player_credit + (now - self._player_tick) * self.PCM_BYTES_PER_SECOND,
                    )
                self._player_tick = now
                credit = int(self._player_credit)
                if credit <= 0:
                    self._playback.wait(self.IO_POLL_SECONDS)
                    continue
                try:
                    # Nonblocking writes occur under the generation lock, so a
                    # cancelled chunk cannot reach a newly opened/reused pipe fd.
                    written = os.write(player.stdin.fileno(), remaining[:credit])
                except (BlockingIOError, InterruptedError):
                    self._playback.wait(self.IO_POLL_SECONDS)
                    continue
                if written == 0:
                    raise RuntimeError("audio player accepted an empty write")
                self._pcm_offset += written
                self._player_credit -= written
                remaining = remaining[written:]
                self._playback.notify_all()

    def _drain_player(self, player, generation):
        with self._playback:
            if generation != self._playback_generation or self.player is not player:
                return
            player.stdin.close()
        deadline = time.monotonic() + self.PLAYBACK_STALL_SECONDS
        while player.poll() is None:
            with self._playback:
                if generation != self._playback_generation or self.player is not player:
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError("audio player did not finish draining")
                self._playback.wait(self.IO_POLL_SECONDS)
        with self._playback:
            if generation == self._playback_generation and self.player is player:
                self.player = None
                if player.returncode != 0:
                    raise RuntimeError(f"audio player exited with status {player.returncode}")
                self._playback.notify_all()

    def _pump_pcm(self):
        try:
            while True:
                with self._playback:
                    if self._closing or self._background_error or not self._playback_enabled:
                        return
                    if self._playback_paused:
                        self._playback.wait(self.IO_POLL_SECONDS)
                        continue
                    while (self._pcm_fences and self._pcm_fences[0] <= self._pcm_offset
                           and self.player is None):
                        self._pcm_fences.popleft()
                    limit = self._pcm_fences[0] if self._pcm_fences else self._pcm_available
                    player, generation = self.player, self._playback_generation
                    offset = self._pcm_offset
                    drain = player is not None and bool(self._pcm_fences) and offset >= limit
                    if not drain and offset >= limit:
                        self._playback.wait(self.IO_POLL_SECONDS)
                        continue
                if drain:
                    self._drain_player(player, generation)
                elif player is None:
                    player = self._spawn_player()
                    if player is not None:
                        try:
                            os.set_blocking(player.stdin.fileno(), False)
                        except Exception:
                            self._stop_process(player)
                            raise
                    with self._playback:
                        install = (not self._closing and not self._playback_paused
                                   and generation == self._playback_generation)
                        if install:
                            self.player = player
                            self._player_tick = None
                            self._player_credit = self.PCM_LEAD_BYTES
                            if player is None:
                                self._playback_enabled = False
                            self._playback.notify_all()
                    if not install:
                        self._stop_process(player)
                else:
                    count = min(self.PCM_READ_BYTES, limit - offset)
                    with open(self.pcm_path, "rb", buffering=0) as pcm:
                        pcm.seek(offset)
                        chunk = pcm.read(count)
                    if len(chunk) != count:
                        raise RuntimeError("talk audio event refers to incomplete PCM")
                    self._write_pcm(player, generation, chunk)
        except Exception as error:
            with self._playback:
                self._background_error = str(error)
                self._playback.notify_all()
            self.cancel_playback()

    def playback_pending(self):
        """True until authorized audio and the player's final drain have finished."""
        with self._playback:
            if self._background_error:
                raise RuntimeError(self._background_error)
            return (self._playback_enabled and not self._playback_paused
                    and (self._pcm_offset < self._pcm_available or self.player is not None))

    def cancel_playback(self):
        """Stop audible backlog now, then refuse further PCM until a terminal fence."""
        with self._playback:
            if not self._playback_enabled:
                return
            self._playback_paused = True
            self._playback_generation += 1
            player, self.player = self.player, None
            self._playback.notify_all()
        self._stop_process(player)

    def settle_playback(self, receipt):
        self._settle_playback_fence(receipt, ("speak_complete", "speak_cancelled"))

    def settle_buffered_cancel(self, opened):
        """Resume only after native context reopening proves no speech remains."""
        self._settle_playback_fence(opened, ("context_open",))

    def _settle_playback_fence(self, receipt, allowed_events):
        with self._playback:
            if not self._playback_enabled or not self._playback_paused:
                return
            end = receipt.get("_pcm_end")
            if (type(end) is not int or end < self._pcm_offset or end > self._pcm_available
                    or receipt.get("event") not in allowed_events):
                raise RuntimeError("playback cancellation lacks an authoritative terminal fence")
            self._pcm_offset = end
            while self._pcm_fences and self._pcm_fences[0] <= end:
                self._pcm_fences.popleft()
            self._playback_paused = False
            self._playback_generation += 1
            self._playback.notify_all()

    def _pump(self):
        try:
            for line in self.proc.stdout:
                event = json.loads(line)
                self._record_pcm(event)
                if not self._queue_event(event):
                    return
        except Exception as error:
            with self._playback:
                self._background_error = str(error)
                self._playback.notify_all()
            self.cancel_playback()
        finally:
            self._queue_event(None)

    def _queue_event(self, event):
        while not self._closing:
            try:
                self.events.put(event, timeout=self.IO_POLL_SECONDS)
                return True
            except queue.Full:
                pass
        return False

    def send(self, op):
        remaining = memoryview((json.dumps(op) + "\n").encode("utf-8"))
        if len(remaining) >= 1024 * 1024:
            raise ValueError("talk operation exceeds the one-MiB wire limit")
        deadline = time.monotonic() + self.CONTROL_WRITE_SECONDS
        while remaining:
            if self._closing or self.proc.poll() is not None:
                raise RuntimeError("ftts closed its control input")
            if time.monotonic() >= deadline:
                raise TimeoutError("ftts stopped consuming control input")
            try:
                written = os.write(self.proc.stdin.fileno(), remaining)
            except (BlockingIOError, InterruptedError):
                time.sleep(self.IO_POLL_SECONDS)
                continue
            if written == 0:
                raise RuntimeError("ftts accepted an empty control write")
            remaining = remaining[written:]

    def wait(self, want, timeout=180.0):
        deadline = time.monotonic() + timeout
        while True:
            try:
                event = self.events.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError("no matching ftts event before deadline") from None
            if event is None:
                raise RuntimeError(self._background_error or
                                   f"ftts closed its event stream (exit {self.proc.poll()})")
            if want(event):
                return event
            if event.get("event") == "session_error":
                raise RuntimeError(event.get("message", "ftts refused the requested operation"))

    def poll_receipt(self, want):
        # Only called after the active reply's first audio, while waiting for
        # another user turn. Progress and audio events have no further consumer.
        try:
            return self.wait(want, timeout=0)
        except TimeoutError:
            return None

    def close(self):
        """Drain normal playback; abort helpers on failure, with finite waits."""
        with self._playback:
            if self._closing:
                return
            normal = self._session_ended and not self._background_error and not self._playback_paused
            remaining = max(0, self._pcm_available - self._pcm_offset)
        error = None
        if normal:
            deadline = (time.monotonic() + remaining / self.PCM_BYTES_PER_SECOND
                        + 2 * self.PLAYBACK_STALL_SECONDS)
            try:
                while self.playback_pending():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("session playback did not finish before its deadline")
                    with self._playback:
                        self._playback.wait(self.IO_POLL_SECONDS)
            except Exception as failure:
                error = failure
        with self._playback:
            self._closing = True
            self._playback_generation += 1
            player, self.player = self.player, None
            self._playback.notify_all()
        for process in (player, self.proc):
            try:
                self._stop_process(process)
            except Exception as failure:
                error = error or failure
        self._reader.join(timeout=1)
        if self._tail.is_alive():
            self._tail.join(timeout=1)
        if self._reader.is_alive() or self._tail.is_alive():
            error = error or RuntimeError("talk output workers did not stop before their deadline")
        elif self.proc.stdout is not None:
            # A detached reader may hold the TextIO lock while waiting on an
            # inherited descriptor; closing it here would defeat bounded teardown.
            self.proc.stdout.close()
        if error is not None:
            raise error


MAX_REPLY_BYTES = 65_536
MAX_CONTEXT_BYTES = 262_144
MAX_HISTORY_MESSAGES = 64
AGENT_TIMEOUT = 120.0
OP_TIMEOUT = 5.0


class SentenceChunks:
    """Keep abbreviations, decimal numbers and incomplete words across reads.

    Sentence ends are emitted once a following separator proves the boundary.
    Long sentences can advance at a known whitespace boundary every 512 chars.
    This is a bounded text splitter, not a linguistic sentence detector.
    """

    abbreviation = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St)|\be\.g|\bi\.e)\.$", re.I)

    def __init__(self):
        self.pending = ""

    def feed(self, text):
        self.pending += text
        chunks = []
        while self.pending:
            boundary = None
            lexical = False
            for index, character in enumerate(self.pending):
                lexical = lexical or character.isalnum()
                if character in "。！？" and lexical:
                    boundary = index + 1
                    break
                if character not in ".!?" or not lexical:
                    continue
                end = index + 1
                while end < len(self.pending) and self.pending[end] in "\"'’”)]":
                    end += 1
                if end == len(self.pending) or not self.pending[end].isspace():
                    continue
                if character == "." and self.abbreviation.search(self.pending[:index + 1]):
                    continue
                boundary = end + 1
                break
            if boundary is None and len(self.pending) > 512:
                boundary = max((i + 1 for i, ch in enumerate(self.pending[:512]) if ch.isspace()), default=0) or None
            if boundary is None:
                if len(self.pending) > 4096:
                    raise ValueError("agent returned more than 4096 characters without a safe text boundary")
                break
            chunk, self.pending = self.pending[:boundary], self.pending[boundary:]
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def finish(self):
        tail, self.pending = self.pending, ""
        return [tail] if tail.strip() else []


def sentence_chunks(text: str):
    splitter = SentenceChunks()
    return splitter.feed(text) + splitter.finish()


class AgentReply:
    """One bounded, cancellable shell helper; stdout contains only flushed UTF-8 text.

    The trusted command is never interpolated with transcript content. Cancellation
    kills its process group on POSIX, including wrapper children holding the pipes.
    Only this object's bounded queue crosses into the conversation owner.
    """

    def __init__(self, command, payload, timeout=AGENT_TIMEOUT):
        if len(payload) > MAX_CONTEXT_BYTES:
            raise ValueError("agent context exceeds the 256 KiB input limit")
        self.command, self.payload, self.timeout = command, payload, timeout
        self.events = queue.Queue(maxsize=16)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.proc = None
        self.started = time.monotonic()
        self.stderr = bytearray()
        self.input_failure = None
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _emit(self, kind, value=None):
        while not self.stopped.is_set():
            try:
                self.events.put((kind, value, time.monotonic()), timeout=0.05)
                return
            except queue.Full:
                pass

    def _stderr(self, stream):
        try:
            while block := stream.read(1024):
                self.stderr.extend(block)
                del self.stderr[:-8192]
        finally:
            stream.close()

    def _input(self, stream):
        try:
            remaining = memoryview(self.payload)
            while remaining and not self.stopped.is_set():
                written = stream.write(remaining)
                if not written:
                    raise BrokenPipeError("agent context write stopped")
                remaining = remaining[written:]
            stream.flush()
        except (BrokenPipeError, OSError) as error:
            self.input_failure = f"agent did not accept its input: {error}"
            self._emit("error", self.input_failure)
        finally:
            stream.close()

    def _run(self):
        input_worker = stderr_worker = None
        try:
            proc = subprocess.Popen(
                self.command, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0, start_new_session=(os.name == "posix"),
            )
            with self.lock:
                self.proc = proc
            if self.stopped.is_set():
                self._kill(proc)
                return
            input_worker = threading.Thread(target=self._input, args=(proc.stdin,), daemon=True)
            stderr_worker = threading.Thread(target=self._stderr, args=(proc.stderr,), daemon=True)
            input_worker.start()
            stderr_worker.start()
            decoder = codecs.getincrementaldecoder("utf-8")("strict")
            count = 0
            while not self.stopped.is_set():
                block = os.read(proc.stdout.fileno(), 4096)
                if not block:
                    break
                count += len(block)
                if count > MAX_REPLY_BYTES:
                    raise ValueError("agent reply exceeds the 64 KiB output limit")
                text = decoder.decode(block)
                if text:
                    self._emit("text", text)
            if not self.stopped.is_set():
                tail = decoder.decode(b"", final=True)
                if tail:
                    self._emit("text", tail)
                status = proc.wait(timeout=max(0.1, self.timeout - (time.monotonic() - self.started)))
                # A wrapper can exit while its children still hold stderr or
                # stdin. Their lifetime belongs to this reply even on success.
                self._kill(proc)
                input_worker.join(timeout=1)
                stderr_worker.join(timeout=1)
                if input_worker.is_alive() or stderr_worker.is_alive():
                    raise RuntimeError("agent descendants retained a reply pipe after completion")
                if self.input_failure:
                    raise RuntimeError(self.input_failure)
                if status:
                    detail = self.stderr.decode("utf-8", "replace").strip()[-1200:]
                    raise RuntimeError(f"agent exited {status}: {detail}")
                self._emit("done")
        except Exception as error:
            if not self.stopped.is_set():
                self._emit("error", str(error))
        finally:
            with self.lock:
                proc = self.proc
            if proc is not None:
                self._kill(proc)
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
                for worker in (input_worker, stderr_worker):
                    if worker is not None:
                        worker.join(timeout=1)
                proc.stdout.close()
            self.done.set()

    @staticmethod
    def _kill(proc):
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass

    def cancel(self):
        self.stopped.set()
        with self.lock:
            proc = self.proc
        if proc is not None:
            self._kill(proc)

    def poll(self):
        if not self.stopped.is_set() and time.monotonic() - self.started >= self.timeout:
            self.cancel()
            raise TimeoutError(f"agent exceeded its {self.timeout:g}-second reply deadline")
        try:
            return self.events.get_nowait()
        except queue.Empty:
            return None


def agent_context(history):
    """Trim oldest history before serialization; preserve roles and interruption evidence."""
    while True:
        messages, interrupted = [], []
        for entry in history:
            if entry["role"] == "assistant" and not entry["content"]:
                continue
            if entry.get("interrupted"):
                interrupted.append(len(messages))
            messages.append({"role": entry["role"], "content": entry["content"]})
        payload = json.dumps({
            "schema": "ftts-talk-agent-v1", "messages": messages,
            "interrupted_assistant_turns": interrupted,
        }, ensure_ascii=False).encode("utf-8") + b"\n"
        if len(history) <= MAX_HISTORY_MESSAGES and len(payload) <= MAX_CONTEXT_BYTES:
            return payload
        if len(history) <= 1:
            raise ValueError("the latest user turn exceeds the agent context limit")
        history.pop(0)


class ReplyTurn:
    def __init__(self, number, user_text, endpoint, assistant):
        self.number, self.user_text, self.endpoint, self.assistant = number, user_text, endpoint, assistant
        self.helper = None
        self.canned_at = None
        self.splitter = SentenceChunks()
        self.chunks = deque()
        self.pending = None
        self.pending_since = None
        self.retry_at = None
        self.op_sequence = 0
        self.reply = ""
        self.submitted = ""
        self.agent_done = False
        self.utterance = None
        self.first_text = self.say_time = self.audio_time = None
        self.first_audio = None
        self.progress_at = time.monotonic()
        self.terminal = None
        self.cancel_requested = False
        self.cancel_acked = False
        self.cancel_pending = False
        self.probe_pending = False
        self.probe_acked = False
        self.cancel_at = None
        self.cancel_id = f"cancel-{number}"
        self.probe_id = f"cancel-fence-{number}"
        self.barge_logged = False


class Conversation:
    """The single owner of capture, generation and speech lifecycle decisions."""

    def __init__(self, args, talk):
        self.args, self.talk = args, talk
        self.history, self.turns = [], []
        self.pending_users = deque()
        self.pending_deltas = []
        self.active = None
        self.number = 0
        self.speech_started_at = None
        self.gate_open, self.gate_close = None, float("-inf")
        # Capture's bounded queue can still contain arrivals from a prior reply
        # when the next one starts. Classify by arrival time, not dispatch time.
        self.closed_gates = deque(maxlen=64)
        self.swallow_utterance = False
        self.gated_drops = 0

    def preamble(self, text):
        if len(text.encode("utf-8")) > MAX_REPLY_BYTES:
            raise ValueError("preamble exceeds the 64 KiB text limit")
        assistant = {"role": "assistant", "content": text}
        self.history.append(assistant)
        turn = ReplyTurn(self.number, None, None, assistant)
        self.number += 1
        turn.reply = turn.submitted = text
        turn.agent_done = True
        turn.say_time = self.gate_open = time.monotonic()
        self.gate_close = float("inf")
        self.active = turn
        self.talk.send({"op": "say", "context": "demo", "text": text, "continue": False})

    def _start(self, user_text, arrival):
        self.history.append({"role": "user", "content": user_text})
        payload = agent_context(self.history)
        assistant = {"role": "assistant", "content": ""}
        self.history.append(assistant)
        turn = ReplyTurn(self.number, user_text, arrival, assistant)
        self.number += 1
        self.active = turn
        if self.args.llm.startswith("exec:"):
            if self.args.llm_input == "user-text":
                payload = user_text.encode("utf-8")
            turn.helper = AgentReply(self.args.llm[5:], payload, self.args.llm_timeout_secs)
        else:
            turn.canned_at = time.monotonic() + self.args.llm_ttft_ms / 1000.0

    def _text(self, turn, text, stamp):
        turn.reply += text
        if len(turn.reply.encode("utf-8")) > MAX_REPLY_BYTES:
            raise ValueError("agent reply exceeds the 64 KiB output limit")
        if text.strip() and turn.first_text is None:
            turn.first_text = stamp
        for chunk in turn.splitter.feed(text):
            turn.chunks.append({"op": "say", "text": chunk, "continue": True})

    def _agent_done(self, turn):
        if not turn.reply.strip():
            raise RuntimeError("agent returned an empty reply; no substitute speech was generated")
        tail = turn.splitter.finish()
        if tail:
            turn.chunks.append({"op": "say", "text": tail[0], "continue": False})
        else:
            turn.chunks.append({"op": "flush"})
        turn.agent_done = True
        turn.assistant["content"] = turn.reply.strip()

    def _send_next(self, turn):
        if turn.cancel_requested or turn.terminal:
            return
        now = time.monotonic()
        if turn.pending is not None:
            if now - turn.pending_since >= OP_TIMEOUT:
                raise TimeoutError("ftts did not accept a text operation within five seconds")
            if turn.retry_at is not None and now >= turn.retry_at:
                self.talk.send(turn.pending)
                turn.retry_at = None
            return
        if not turn.chunks:
            return
        operation = dict(turn.chunks[0], context="demo", id=f"reply-{turn.number}-{turn.op_sequence}")
        turn.op_sequence += 1
        turn.pending, turn.pending_since = operation, now
        if operation["op"] == "say" and turn.say_time is None:
            turn.say_time = self.gate_open = now
            turn.progress_at = now
            self.gate_close = float("inf")
        self.talk.send(operation)

    def interrupt(self):
        turn = self.active
        if turn is None or turn.cancel_requested:
            return
        turn.cancel_requested, turn.cancel_at = True, time.monotonic()
        if turn.helper:
            turn.helper.cancel()
        turn.chunks.clear()
        if turn.terminal is not None:
            self.talk.cancel_playback()
            self._interrupted(turn, turn.terminal)
            self.talk.settle_playback(turn.terminal)
        elif turn.say_time is not None:
            self.talk.cancel_playback()
            turn.cancel_pending = True
            self.talk.send({"op": "cancel", "context": "demo", "id": turn.cancel_id})
        else:
            # No say has crossed the protocol; no model or PCM receipt is owed.
            turn.terminal = {"event": "not_started_cancel", "spoken_text": "", "frames_delivered": 0}
            self._interrupted(turn, turn.terminal)

    def _interrupted(self, turn, receipt):
        if turn.barge_logged:
            return
        turn.barge_logged = True
        prefix = receipt.get("spoken_text", turn.submitted)
        turn.assistant.update(content=prefix, interrupted=True)
        if receipt["event"] in ("speak_cancelled", "buffered_cancel", "not_started_cancel"):
            log({"turn": "barge-in", "spoken_upper_bound": prefix,
                 "frames_delivered": receipt.get("frames_delivered", 0)})
        else:
            # EOS can precede buffered playback. There is no new engine prefix
            # receipt in that case: the submitted reply is only an upper bound.
            log({"event": "playback_interrupted", "spoken_upper_bound": prefix,
                 "note": "generation already ended; physical playback may have heard less"})

    def _talk_event(self, event):
        if event is None:
            raise RuntimeError("ftts closed its event stream before shutdown")
        kind, turn = event.get("event"), self.active
        if kind == "session_error":
            # The frozen session_error has no correlation ID. Refusals are
            # matched only while this exact control is the outstanding owner;
            # no next turn or helper can start before it settles.
            if (turn and event.get("kind") == "idle" and turn.cancel_pending
                    and turn.terminal and turn.terminal["event"] == "speak_complete"):
                turn.cancel_pending = False
                return
            if turn and event.get("kind") == "busy" and turn.probe_pending:
                turn.probe_pending = False
                return
            if turn and event.get("kind") == "backpressure" and turn.pending:
                if not turn.cancel_requested:
                    turn.retry_at = time.monotonic() + 0.05
                return
            raise RuntimeError(f"ftts refused the reply: {event.get('message', event)}")
        if turn is None:
            return
        if kind == "ack":
            if event.get("id") == turn.cancel_id:
                turn.cancel_acked = True
                turn.cancel_pending = False
                turn.pending = turn.pending_since = turn.retry_at = None
                if turn.utterance is None and turn.terminal is None:
                    # A cancel ACK can precede a real queued speak_start. Reopen
                    # only succeeds once the router has no active utterance, so
                    # its result distinguishes discarded buffered text safely.
                    turn.probe_pending = True
                    self.talk.send({"op": "open", "context": "demo", "voice": self.args.voice,
                                    "seed": 7, "id": turn.probe_id})
            elif event.get("id") == turn.probe_id and turn.probe_pending:
                turn.probe_acked = True
            elif turn.pending and event.get("id") == turn.pending["id"]:
                if turn.pending["op"] == "say":
                    turn.submitted += turn.pending["text"]
                if turn.chunks:
                    turn.chunks.popleft()
                turn.pending = turn.pending_since = turn.retry_at = None
            return
        if event.get("context") != "demo":
            return
        if kind == "context_open" and turn.probe_pending:
            if not turn.probe_acked:
                raise RuntimeError("context reopen arrived without its correlated acknowledgement")
            turn.probe_pending = False
            self.talk.settle_buffered_cancel(event)
            if turn.terminal is None:
                turn.terminal = {"event": "buffered_cancel", "spoken_text": "", "frames_delivered": 0}
                self._interrupted(turn, turn.terminal)
            return
        if kind == "speak_start":
            if turn.utterance is not None and turn.utterance != event["utterance"]:
                raise RuntimeError("ftts started a second utterance before the previous receipt")
            turn.utterance = event["utterance"]
            turn.progress_at = time.monotonic()
        elif event.get("utterance") == turn.utterance and kind == "audio":
            turn.progress_at = time.monotonic()
            if turn.audio_time is None:
                turn.audio_time, turn.first_audio = time.monotonic(), event
        elif event.get("utterance") == turn.utterance and kind in ("speak_complete", "speak_cancelled"):
            turn.terminal = event
            if turn.cancel_requested:
                self._interrupted(turn, event)
                self.talk.settle_playback(event)
            elif kind == "speak_cancelled":
                raise RuntimeError("ftts cancelled an utterance without a requested interruption")
            elif not turn.agent_done or turn.chunks:
                raise RuntimeError("ftts completed before all agent text was accepted; refusing an inaccurate conversation history")

    def _retire(self, turn):
        if (turn.terminal is None or turn.cancel_pending or turn.probe_pending
                or self.talk.playback_pending()):
            return
        if turn.helper and not turn.helper.done.is_set():
            return
        if turn.endpoint is not None and turn.audio_time is not None:
            result = {
                "turn": len(self.turns), "user_text": turn.user_text,
                "reply": turn.assistant["content"],
                "llm_ttft_ms": round((turn.first_text - turn.endpoint) * 1000),
                "say_to_first_audio_ms": round((turn.audio_time - turn.say_time) * 1000),
                "voice_to_voice_ms": round((turn.audio_time - turn.endpoint) * 1000),
                "ttfa_ms_reported": turn.first_audio.get("ttfa_ms"),
            }
            self.turns.append(result)
            log(result)
        self.gate_close = time.monotonic() + self.args.gate_hangover_ms / 1000.0
        if self.gate_open is not None:
            self.closed_gates.append((self.gate_open, self.gate_close))
        self.gate_open = None
        self.active = None
        self.speech_started_at = None

    def tick(self):
        # Never wait for agent output or first audio here: capture events continue
        # being dispatched while either producer is idle or backpressured.
        self.talk.playback_pending()  # surface player/reader faults even before a terminal
        for _ in range(256):
            try:
                self._talk_event(self.talk.events.get_nowait())
            except queue.Empty:
                break
        turn = self.active
        if turn is not None:
            if turn.cancel_requested:
                if ((turn.terminal is None or turn.cancel_pending or turn.probe_pending)
                        and time.monotonic() - turn.cancel_at >= 10):
                    raise TimeoutError("ftts did not settle the interrupted utterance")
            elif turn.say_time is not None and turn.terminal is None and time.monotonic() - turn.progress_at >= 180:
                raise TimeoutError("ftts made no speech progress for 180 seconds")
            elif not turn.agent_done:
                if turn.helper:
                    for _ in range(16):
                        item = turn.helper.poll()
                        if item is None:
                            break
                        kind, value, stamp = item
                        if kind == "text":
                            self._text(turn, value, stamp)
                        elif kind == "done":
                            self._agent_done(turn)
                            break
                        else:
                            raise RuntimeError(f"agent reply failed: {value}")
                elif time.monotonic() >= turn.canned_at:
                    reply = CANNED_REPLIES[(turn.number - bool(self.args.preamble)) % len(CANNED_REPLIES)]
                    self._text(turn, reply, time.monotonic())
                    self._agent_done(turn)
            self._send_next(turn)
            self._retire(turn)
        if self.active is None and self.pending_users:
            self._start(*self.pending_users.popleft())

    def fw_event(self, event, arrival):
        kind = event.get("event")
        if self.args.listen and not self.args.barge_in:
            in_gate = (self.gate_open is not None and self.gate_open <= arrival <= self.gate_close
                       or any(start <= arrival <= end for start, end in self.closed_gates))
            if kind == "speech_started":
                self.swallow_utterance = in_gate
                if in_gate:
                    self.gated_drops += 1
                    return
            elif kind in ("transcript.partial", "transcript.delta", "utterance_end") and (in_gate or self.swallow_utterance):
                if kind == "utterance_end":
                    self.swallow_utterance = False
                    self.pending_deltas.clear()
                self.gated_drops += 1
                return
        allow_barge = not self.args.listen or self.args.barge_in
        if kind == "speech_started":
            self.speech_started_at = arrival if self.active and allow_barge else None
        elif kind == "utterance_end":
            self.speech_started_at = None
        elif (self.speech_started_at is not None and kind in ("transcript.partial", "transcript.delta")
              and event.get("text", "").strip() and arrival - self.speech_started_at >= 0.5):
            self.speech_started_at = None
            self.interrupt()
        if kind == "transcript.delta" and event.get("text"):
            fresh = event["text"]
            if self.pending_deltas and fresh.startswith(" ".join(self.pending_deltas)):
                log({"warning": "cumulative-shaped delta — fw contract violation", "text": fresh[:120]})
            self.pending_deltas.append(fresh)
            if sum(len(text.encode("utf-8")) for text in self.pending_deltas) > MAX_REPLY_BYTES:
                raise ValueError("capture utterance exceeds the 64 KiB text limit")
        if kind == "utterance_end":
            text = event.get("text") or " ".join(self.pending_deltas).strip()
            self.pending_deltas.clear()
            if not text:
                return
            if len(text.encode("utf-8")) > MAX_REPLY_BYTES:
                raise ValueError("capture utterance exceeds the 64 KiB text limit")
            if len(self.pending_users) >= 4:
                raise RuntimeError("more than four user turns are waiting for an assistant reply")
            self.pending_users.append((text, arrival))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ftts", default=os.environ.get("FTTS_BIN", "ftts"))
    parser.add_argument("--resident", action="store_true", help="share ftts's resident model across conversations")
    parser.add_argument("--replay", default=str(FIXTURES / "normal_turn.ndjson"))
    parser.add_argument(
        "--listen",
        default=None,
        help="LIVE mode: shell command producing fw robot-listen NDJSON on stdout "
             "(e.g. \"fw robot listen --source mic\"); overrides --replay",
    )
    parser.add_argument(
        "--barge-in",
        action="store_true",
        help="live mode only: trust the capture side's echo cancellation (AEC spike "
             "arm 1) and allow cancel-on-speech_started while the agent speaks; "
             "WITHOUT this flag the mic is gated during agent speech (arm 2)",
    )
    parser.add_argument(
        "--gate-hangover-ms",
        type=int,
        default=150,
        help="arm-2 gate tail: fw events arriving this soon after the agent stops "
             "speaking are still attributed to self-hearing and dropped",
    )
    parser.add_argument("--voice", default="matt")
    parser.add_argument("--llm-ttft-ms", type=int, default=300, help="simulated canned-LLM first-sentence latency")
    parser.add_argument(
        "--llm",
        default="canned",
        help="'canned' or 'exec:<trusted shell command>'; exec receives versioned "
             "conversation JSON on stdin and streams flushed raw UTF-8 text on stdout",
    )
    parser.add_argument("--llm-input", choices=("conversation-json", "user-text"), default="conversation-json",
                        help="exec stdin contract; user-text is an explicit stateless compatibility mode")
    parser.add_argument("--llm-timeout-secs", type=float, default=AGENT_TIMEOUT,
                        help="absolute lifetime limit for each exec helper (default 120 seconds)")
    parser.add_argument("--turns", type=int, default=1,
                        help="replay the fixture this many times for a longer table")
    parser.add_argument("--session-dir", default="/tmp/ftts-talk-demo")
    parser.add_argument("--play", action="store_true", help="play PCM through sox/ffplay if present")
    parser.add_argument(
        "--preamble",
        default=None,
        help="start this agent reply BEFORE replaying — the barge_in fixture presumes "
             "the agent is already mid-speech when the user interrupts (try it with a "
             "long sentence)",
    )
    args = parser.parse_args()

    if args.llm != "canned" and not (args.llm.startswith("exec:") and args.llm[5:].strip()):
        parser.error("--llm must be canned or exec:<trusted shell command>")
    if not 0 < args.llm_timeout_secs <= 3600:
        parser.error("--llm-timeout-secs must be greater than zero and at most 3600")
    if not 1 <= args.turns <= 1000:
        parser.error("--turns must be between 1 and 1000")
    if args.gate_hangover_ms < 0 or args.llm_ttft_ms < 0:
        parser.error("latency and gate delays cannot be negative")
    fixture = []
    if not args.listen:
        path = Path(args.replay)
        if path.stat().st_size > 4 * 1024 * 1024:
            parser.error("replay fixture exceeds the 4 MiB limit")
        fixture = [
            json.loads(line) for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    talk = Talk(args.ftts, Path(args.session_dir), args.play, resident=args.resident)
    conversation = Conversation(args, talk)
    source_stop = threading.Event()
    fw_events = queue.Queue(maxsize=64)
    fw_proc = None

    def put_event(event):
        item = (time.monotonic(), event)
        while not source_stop.is_set():
            try:
                fw_events.put(item, timeout=0.05)
                return
            except queue.Full:
                pass

    def timestamp(stamp):
        if isinstance(stamp, (int, float)):
            return float(stamp)
        from datetime import datetime
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()

    def source():
        try:
            if fw_proc is not None:
                while not source_stop.is_set():
                    line = fw_proc.stdout.readline(1024 * 1024 + 1)
                    if not line:
                        break
                    if len(line) > 1024 * 1024:
                        raise ValueError("capture event exceeds the 1 MiB line limit")
                    if line.strip():
                        put_event(json.loads(line))
            else:
                previous = None
                for _ in range(args.turns):
                    for event in fixture:
                        stamp = event.get("ts")
                        if stamp is not None:
                            current = timestamp(stamp)
                            if previous is not None and source_stop.wait(min(max(current - previous, 0.0), 3.0)):
                                return
                            previous = current
                        put_event(event)
        except Exception as error:
            put_event({"event": "demo.source_error", "message": str(error)})
        finally:
            put_event(None)

    try:
        talk.send({"op": "open", "context": "demo", "voice": args.voice, "seed": 7, "id": "open"})
        talk.wait(lambda event: event["event"] == "context_open")
        if args.preamble:
            conversation.preamble(args.preamble)
            deadline = time.monotonic() + 180
            while conversation.active and conversation.active.audio_time is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("preamble produced no audio before its deadline")
                conversation.tick()
                time.sleep(0.01)
            log({"note": "preamble speaking; the fixture timeline now runs against it"})
        if args.listen:
            fw_proc = subprocess.Popen(
                args.listen, shell=True, stdout=subprocess.PIPE, text=True,
                start_new_session=(os.name == "posix"),
            )
        threading.Thread(target=source, daemon=True).start()
        input_done = False
        try:
            while not input_done or conversation.active or conversation.pending_users:
                conversation.tick()
                try:
                    arrival, event = fw_events.get(timeout=0.01)
                except queue.Empty:
                    continue
                if event is None:
                    input_done = True
                    if fw_proc is not None:
                        status = fw_proc.wait(timeout=2)
                        if status:
                            raise RuntimeError(f"capture command exited with status {status}")
                    continue
                kind = event.get("event")
                if kind == "demo.source_error":
                    raise RuntimeError(f"capture stream failed: {event['message']}")
                if kind in ("session_start", "listen.session_start", "session_stats"):
                    log({"note": "listen lifecycle", "fw": event})
                else:
                    conversation.fw_event(event, arrival)
        except KeyboardInterrupt:
            log({"note": "interrupted; stopping reply generation and collecting capture's final flush"})
            conversation.pending_users.clear()
            conversation.interrupt()
            if fw_proc and fw_proc.poll() is None:
                if os.name == "posix":
                    os.killpg(fw_proc.pid, signal.SIGINT)
                else:
                    fw_proc.terminate()
                until = time.monotonic() + 2
                while time.monotonic() < until:
                    try:
                        _, event = fw_events.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if event and event.get("event") == "utterance_end" and event.get("text"):
                        conversation.history.append({"role": "user", "content": event["text"][:MAX_REPLY_BYTES]})
                        log({"note": "final flushed utterance captured; no reply generated"})
            until = time.monotonic() + 10
            while conversation.active and time.monotonic() < until:
                conversation.tick()
                time.sleep(0.01)
            if conversation.active:
                raise TimeoutError("interrupted conversation did not settle")
        talk.send({"op": "shutdown"})
        talk.wait(lambda event: event["event"] == "session_end", timeout=10)
        talk.proc.stdin.close()
    finally:
        source_stop.set()
        if conversation.active and conversation.active.helper:
            conversation.active.helper.cancel()
        try:
            if fw_proc and fw_proc.poll() is None:
                AgentReply._kill(fw_proc)
                fw_proc.wait(timeout=2)
        finally:
            talk.close()

    turns = conversation.turns
    if turns:
        v2v = sorted(turn["voice_to_voice_ms"] for turn in turns)
        tts = sorted(turn["say_to_first_audio_ms"] for turn in turns)
        mode = "live-arm1-barge-in" if args.listen and args.barge_in else "live-arm2-gated" if args.listen else "replay"
        log({
            "summary": True, "mode": mode, "turns": len(turns),
            "gated_events_dropped": conversation.gated_drops if args.listen else None,
            "voice_to_voice_ms": {"p50": v2v[len(v2v) // 2], "p95": v2v[min(len(v2v) - 1, int(len(v2v) * 0.95))], "max": v2v[-1]},
            "say_to_first_audio_ms": {"p50": tts[len(tts) // 2], "max": tts[-1]},
            "host_load_avg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
            "note": "canned first-text latency is simulated; exec first-text and delivered-audio times are measured",
        })
    log({"final_transcript": [
        f"{entry['role']}{' (interrupted; upper bound)' if entry.get('interrupted') else ''}: {entry['content']}"
        for entry in conversation.history if entry["content"]
    ]})

if __name__ == "__main__":
    main()
