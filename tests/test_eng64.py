"""ENG-64, the code audit's L4, L5, L6 and L7 and the NaN min_chance (bell-research Bell/BELL_CODE_AUDIT_2026-11-22/FINDINGS.md,
"Sorted, 28 November 2026"), on the scripted speech-to-text and the local stand-in of the Rabel API of test_plugin_rabel."""

from __future__ import annotations

import math

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectionError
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
    """records the conn_options its streams are opened with; its first stream fails as a provider's would"""

    def __init__(self, script, fail_first=False):
        super().__init__(script)
        self.opened = []
        self.fail_first = fail_first

    def stream(self, *, language=NOT_GIVEN, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        self.opened.append(conn_options)
        if self.fail_first and len(self.opened) == 1:
            return FailingStream(stt=self, conn_options=conn_options)
        return (NoWaitStream if self.fail_first else ScriptedStream)(stt=self, conn_options=conn_options)


class NoWaitStream(ScriptedStream):
    """the stream opened again after a failure: the test's one audio frame went to the failed stream, so it starts on its own"""

    async def _run(self) -> None:
        self.push_frame(
            rtc.AudioFrame(data=bytes(320), sample_rate=16000, num_channels=1, samples_per_channel=160)
        )
        await super()._run()


class FailingStream(ScriptedStream):
    async def _run(self) -> None:
        await self._input_ch.recv()
        raise APIConnectionError("the provider is down")


async def test_the_inner_stream_does_not_retry_and_the_error_reaches_livekit():
    inner = RecordingSTT(TURN, fail_first=True)
    runner, url = await serve(FakeAPI(v=2))
    errors = []
    try:
        async with aiohttp.ClientSession() as http:
            w = rabel.STT(inner, api_key="test", base_url=url, http_session=http)
            w.on("error", errors.append)
            out = await collect(w, settle=3.5, wait_ready=w)
    finally:
        await runner.cleanup()
    assert [o.max_retry for o in inner.opened] == [0, 0]          # each inner stream: no retries of its own
    assert inner.opened[0].timeout == DEFAULT_API_CONNECT_OPTIONS.timeout
    assert len(errors) == 1 and errors[0].recoverable              # LiveKit hears the failure, as retryable, once
    assert (T.FINAL_TRANSCRIPT, "I'd like to check my balance.") in out   # the wrapper's own retry reopened the inner stream
