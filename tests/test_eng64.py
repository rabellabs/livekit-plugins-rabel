"""ENG-64, the code audit's L4, L5, L6 and L7 and the NaN min_chance (bell-research Bell/BELL_CODE_AUDIT_2026-11-22/FINDINGS.md,
"Sorted, 28 November 2026"), on the scripted speech-to-text and the local stand-in of the Rabel API of test_plugin_rabel."""

from __future__ import annotations

import asyncio
import math

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, stt
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN
from livekit.plugins import rabel
from livekit.plugins.rabel import _bell
from livekit.plugins.rabel import stt as rabel_stt

from test_plugin_rabel import (
    AFTER,
    BEFORE,
    COMMIT,
    SAVINGS,
    TURN,
    _four_early_starts,  # noqa: F401  (autouse: the README's max_retries 4, as the other tests)
    FakeAPI,
    ScriptedStream,
    ScriptedSTT,
    T,
    collect,
    ev,
    serve,
    wrapped_run,
)

pytestmark = pytest.mark.unit


# ------------------------------------------------------------------ min_chance NaN


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 10**400], ids=["nan", "inf", "-inf", "huge"])
async def test_min_chance_not_finite_is_refused(bad):
    with pytest.raises(ValueError, match="finite"):
        rabel.STT(ScriptedSTT(TURN), api_key="test", min_chance=bad)
    w = rabel.STT(ScriptedSTT(TURN), api_key="test", min_chance=0.8)
    with pytest.raises(ValueError, match="finite"):
        w.update_options(min_chance=bad)
    assert w._min_chance == 0.8


# ------------------------------------------------------------------ L6: an error status that is not a number


def _conn():
    return _bell.BellConnection(url="http://127.0.0.1:9", api_key="test", hello={"type": "hello"}, on_guess=lambda m: None)


@pytest.mark.parametrize("status", [[400], {"a": 1}, "400", None, True])
async def test_an_error_status_that_is_not_an_integer_never_raises(status):
    c = _conn()
    wait = c._wait_after(1, None, {"type": "error", "status": status, "error": "x"}, False)
    assert isinstance(wait, float) and wait > 0       # not a stop: the conversation is reopened on the back-off
    c._log_refusal({"status": status, "error": ["y"] * 1000, "message": "m"})
    assert all(len(k) <= 80 for k in c._logged)


async def test_a_stop_status_still_stops():
    c = _conn()
    assert c._wait_after(1, None, {"type": "error", "status": 401, "error": "bad_key"}, False) is None


async def test_the_logged_kinds_are_bounded():
    c = _conn()
    for i in range(500):
        c._log_refusal({"status": 500 + i, "error": f"e{i}", "message": "m"})
    assert len(c._logged) == 64


async def test_a_guess_over_1000_characters_is_dropped_unread():
    long = "i'd like " + "very " * 250 + "much"
    out, counts = await wrapped_run(TURN, FakeAPI(answers={"I'd like": long}, v=2))
    assert counts.get("guess_too_long") == 1 and "guess_sent" not in counts
    assert all(e[0] != T.PREFLIGHT_TRANSCRIPT or e[1] == "I'd like to check my balance." for e in out)


# ------------------------------------------------------------------ L4: a speech-to-text that sends no speech events

NO_SPEECH_EVENTS = [
    ev(0.05, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
    ev(0.30, T.FINAL_TRANSCRIPT, "I'd like to check my balance."),
    ev(0.40, COMMIT, "I'd like to check my balance."),
    ev(0.65, T.INTERIM_TRANSCRIPT, "and my", 0.95),
    ev(1.20, T.FINAL_TRANSCRIPT, "And my savings please."),
    ev(1.30, COMMIT, "And my savings please."),
]


async def test_livekits_commit_ends_bells_turn_when_the_stt_sends_no_speech_events():
    api = FakeAPI(v=2)
    await wrapped_run(NO_SPEECH_EVENTS, api)
    kinds = [(m["type"], m.get("text")) for m in api.received if m["type"] in ("heard", "end_of_turn")]
    ends = [i for i, k in enumerate(kinds) if k[0] == "end_of_turn"]
    assert len(ends) == 2, kinds                      # before: one turn all call long, ended only at the stream's close
    first_end, second_heard = ends[0], kinds.index(("heard", "and my"))
    assert first_end < second_heard                   # the first turn ended at LiveKit's commit, before the next words


async def test_with_speech_events_the_commit_does_not_end_the_turn():
    api = FakeAPI(v=2)
    await wrapped_run([*BEFORE, ev(0.45, COMMIT, "I'd like to check my balance."), *AFTER], api)
    assert sum(m["type"] == "end_of_turn" for m in api.received) == 2   # ended by the speech events, as before


# ------------------------------------------------------------------ L7: a turn LiveKit never commits (StopResponse)


async def test_a_reply_livekit_dropped_stops_holding_guesses(monkeypatch):
    # the final at 0.30 starts LiveKit's own early reply; the agent's on_user_turn_completed raises StopResponse, so no
    # commit comes. Past LiveKit's endpointing wait (made short here), the next turn's guess is sent
    monkeypatch.setattr(rabel_stt, "_max_endpointing_s", lambda: 0.1)
    monkeypatch.setattr(rabel_stt, "_WAIT_MARGIN_S", 0.0)
    out, counts = await wrapped_run([*BEFORE, *AFTER], FakeAPI(answers=SAVINGS, v=2))
    assert counts.get("livekit_wait_let_go") == 1
    assert (T.PREFLIGHT_TRANSCRIPT, "and my savings please.") in out
    assert "guess_held_while_livekit_waits" not in counts


async def test_within_livekits_endpointing_wait_the_guess_is_still_held():
    out, counts = await wrapped_run([*BEFORE, *AFTER], FakeAPI(answers=SAVINGS, v=2))   # LiveKit's 3 s default
    assert counts["guess_held_while_livekit_waits"] == 1 and "livekit_wait_let_go" not in counts


async def test_the_endpointing_wait_is_livekits_default_outside_a_job():
    assert rabel_stt._max_endpointing_s() == 3.0


# ------------------------------------------------------------------ L5: one layer of retries, the error seen by LiveKit


class RecordingSTT(ScriptedSTT):
    """records the conn_options its streams are opened with; with `fails`, each stream's first `fails` connections fail as a
    provider's would: before the stream reads any audio (Deepgram connects first, then starts its sender)"""

    def __init__(self, script, fails=0):
        super().__init__(script)
        self.opened = []
        self.fails = fails

    def stream(self, *, language=NOT_GIVEN, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        self.opened.append(conn_options)
        return FlakyStream(stt=self, conn_options=conn_options)


class FlakyStream(ScriptedStream):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.attempts = 0

    async def _run(self) -> None:
        self.attempts += 1
        if self.attempts <= self._stt.fails:
            await asyncio.sleep(0.05)                                 # connecting, while the caller's audio queues
            raise APIConnectionError("the provider is down")
        await super()._run()


async def test_the_inner_stream_retries_in_place_and_each_error_reaches_livekit():
    inner = RecordingSTT(TURN, fails=1)
    runner, url = await serve(FakeAPI(v=2))
    errors = []
    try:
        async with aiohttp.ClientSession() as http:
            w = rabel.STT(inner, api_key="test", base_url=url, http_session=http)
            w.on("error", errors.append)
            out = await collect(w, settle=3.5, wait_ready=w)
    finally:
        await runner.cleanup()
    assert len(inner.opened) == 1                                  # one inner stream, opened once
    assert inner.opened[0].max_retry == DEFAULT_API_CONNECT_OPTIONS.max_retry   # with the session's retries
    assert inner.opened[0].timeout == DEFAULT_API_CONNECT_OPTIONS.timeout
    assert len(errors) == 1 and errors[0].recoverable              # LiveKit hears the failure on this STT, as retryable, once
    # the one audio frame was queued in the inner stream while its first connection failed; its retry read it
    assert (T.FINAL_TRANSCRIPT, "I'd like to check my balance.") in out


class CountingStream(stt.RecognizeStream):
    """fails its first connection before reading any audio, then counts the frames it gets and ends the turn"""

    received = 0
    attempts = 0

    async def _run(self) -> None:
        CountingStream.attempts += 1
        if CountingStream.attempts == 1:
            await asyncio.sleep(0.1)
            raise APIConnectionError("timed out connecting")
        async for f in self._input_ch:
            if isinstance(f, rtc.AudioFrame):
                CountingStream.received += 1
                if CountingStream.received == 5:
                    self._event_ch.send_nowait(stt.SpeechEvent(
                        type=T.FINAL_TRANSCRIPT, alternatives=[stt.SpeechData(language="en", text="check my balance")]))


class CountingSTT(ScriptedSTT):
    def stream(self, *, language=NOT_GIVEN, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        return CountingStream(stt=self, conn_options=conn_options)


async def test_audio_sent_while_the_connection_fails_reaches_the_retry():
    """Devin's review of #8809 (30 November): a caller says "check my balance" while the provider's connection opens; that
    attempt fails and the retry succeeds. Every frame sent before the failure reaches the retry (1.9.0.4 lost them: its retry
    opened a new inner stream)"""
    CountingStream.received = CountingStream.attempts = 0
    w = rabel.STT(CountingSTT(TURN), api_key="test", base_url="ws://127.0.0.1:9")    # Bell off: no API reachable
    s = w.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=0.05, timeout=5))
    for _ in range(5):                                             # all queued before the first connection fails
        s.push_frame(rtc.AudioFrame(data=bytes(320), sample_rate=16000, num_channels=1, samples_per_channel=160))
    out = []

    async def read():
        async for e in s:
            out.append((e.type, e.alternatives[0].text if e.alternatives else None))
            if e.type == T.FINAL_TRANSCRIPT:
                return
    await asyncio.wait_for(read(), 5)
    await s.aclose()
    await w.aclose()
    assert CountingStream.attempts == 2 and CountingStream.received == 5
    assert out[-1] == (T.FINAL_TRANSCRIPT, "check my balance")


async def test_when_every_retry_fails_livekit_hears_each_once_and_the_stream_ends():
    inner = RecordingSTT(TURN, fails=10)
    errors = []
    w = rabel.STT(inner, api_key="test", base_url="ws://127.0.0.1:9")
    w.on("error", errors.append)
    s = w.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=0.01, timeout=5))
    s.push_frame(rtc.AudioFrame(data=bytes(320), sample_rate=16000, num_channels=1, samples_per_channel=160))
    with pytest.raises(APIConnectionError):
        async for _ in s:
            pass
    await s.aclose()
    await w.aclose()
    assert len(inner.opened) == 1
    assert [e.recoverable for e in errors] == [True, True, False]  # two retried, one final: none twice
