"""inferna.core: TokenStream, AsyncSession."""

import asyncio
import gc
import threading

import pytest

import inferna.llama.llama_cpp as cy
from inferna import core

PROMPT = "The capital of France is"


@pytest.fixture(scope="module")
def model(model_path):
    cy.disable_logging()
    return core.Model(model_path)


@pytest.fixture
def session(model):
    s = core.Session(model, n_ctx=512)
    yield s
    s.close()


def greedy():
    o = core.SamplerOptions()
    o.temperature = 0.0
    return o


@pytest.mark.cpu_exact
@pytest.mark.parametrize("stop", [[], ["Eiffel Tower"]])
def test_stream_matches_generate(session, stop):
    ref = session.generate(PROMPT, greedy(), max_tokens=24, stop=stop)
    ts = session.stream(PROMPT, greedy(), max_tokens=24, stop=stop)
    assert ts.result is None
    assert "".join(ts) == ref.text
    assert (ts.result.tokens, ts.result.finish_reason) == (ref.tokens, ref.finish_reason)


def test_session_is_busy_until_stream_ends(session):
    ts = session.stream(PROMPT, greedy(), max_tokens=8)
    for call in (lambda: session.generate(PROMPT, max_tokens=1), session.close, lambda: session.stream(PROMPT)):
        with pytest.raises(RuntimeError, match="in use"):
            call()
    list(ts)
    assert session.generate(PROMPT, greedy(), max_tokens=2).finish_reason == "length"


@pytest.mark.parametrize("how", ["close", "with", "gc"])
def test_early_exit_cancels_and_frees_session(session, how):
    if how == "close":
        ts = session.stream(PROMPT, greedy(), max_tokens=10_000)
        next(ts)
        ts.close()
        ts.close()
        assert ts.result.finish_reason == "cancelled"
        assert list(ts) == []
    elif how == "with":
        with session.stream(PROMPT, greedy(), max_tokens=10_000) as ts:
            next(ts)
        assert ts.result.finish_reason == "cancelled"
    else:
        next(session.stream(PROMPT, greedy(), max_tokens=10_000))
        gc.collect()
    assert session.generate(PROMPT, greedy(), max_tokens=2).finish_reason == "length"


def test_close_before_first_piece_cancels(session):
    ts = session.stream("word " * 400, greedy(), max_tokens=10_000)
    ts.close()
    assert ts.result.finish_reason == "cancelled"
    assert ts.result.tokens == []


def test_stream_error_raises_once(session):
    ts = session.stream("word " * 2000, greedy(), max_tokens=1)
    with pytest.raises(ValueError, match="does not fit"):
        next(ts)
    assert list(ts) == []
    assert ts.result is None
    assert session.generate(PROMPT, greedy(), max_tokens=2).tokens


def test_cancel_and_close_from_other_threads(session):
    for stop in (session.cancel, None):
        ts = session.stream(PROMPT, greedy(), max_tokens=10_000)
        next(ts)
        t = threading.Thread(target=stop or ts.close)
        t.start()
        rest = list(ts)  # blocks in __next__ until the other thread stops it
        t.join()
        assert len(rest) < 10_000
        assert ts.result.finish_reason == "cancelled"


@pytest.mark.cpu_exact
def test_slow_consumer_gets_every_piece(session):
    ref = session.generate(PROMPT, greedy(), max_tokens=100)
    ts = session.stream(PROMPT, greedy(), max_tokens=100)
    first = next(ts)
    threading.Event().wait(0.5)  # the worker fills the queue and waits
    assert first + "".join(ts) == ref.text


@pytest.mark.cpu_exact
async def test_async_generate_and_stream(session):
    ref = session.generate(PROMPT, greedy(), max_tokens=16)
    a = core.AsyncSession(session)
    pieces = []
    r = await a.generate(PROMPT, greedy(), max_tokens=16, on_token=pieces.append)
    assert (r.tokens, "".join(pieces)) == (ref.tokens, ref.text)
    assert "".join([p async for p in a.stream(PROMPT, greedy(), max_tokens=16)]) == ref.text


async def test_async_break_frees_session(session):
    a = core.AsyncSession(session)
    async for _ in a.stream(PROMPT, greedy(), max_tokens=10_000):
        break
    assert session.generate(PROMPT, greedy(), max_tokens=2).finish_reason == "length"


async def test_async_task_cancel_stops_generation(session):
    a = core.AsyncSession(session)
    started = asyncio.Event()
    task = asyncio.create_task(a.generate(PROMPT, greedy(), max_tokens=10_000, on_token=lambda p: started.set()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (await a.generate(PROMPT, greedy(), max_tokens=2)).finish_reason == "length"


async def test_async_concurrent_call_raises(session):
    a = core.AsyncSession(session)
    async with a.stream(PROMPT, greedy(), max_tokens=8) as s:
        with pytest.raises(RuntimeError, match="in use"):
            await a.generate(PROMPT, max_tokens=1)
        assert [p async for p in s]
    assert s.result.finish_reason == "length"
