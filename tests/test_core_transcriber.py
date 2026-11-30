"""inferna.core.Transcriber: whisper_full without the GIL, returning segments."""

import array
import gc
import threading
import wave
from pathlib import Path

import pytest

from inferna import core

wh = pytest.importorskip("inferna.whisper.whisper_cpp")

MODEL = Path("models/ggml-base.en.bin")
JFK = Path("tests/samples/jfk.wav")
pytestmark = pytest.mark.skipif(not (MODEL.exists() and JFK.exists()), reason="needs ggml-base.en.bin and jfk.wav")


@pytest.fixture(scope="module")
def audio():
    with wave.open(str(JFK), "rb") as w:
        assert (w.getsampwidth(), w.getframerate(), w.getnchannels()) == (2, 16000, 1)
        pcm = array.array("h", w.readframes(-1))
    return array.array("f", (s / 32768.0 for s in pcm))


@pytest.fixture(scope="module")
def tr():
    wh.disable_logging()
    t = core.Transcriber(str(MODEL), use_gpu=False)
    yield t
    t.close()
    gc.collect()


def reference(audio):
    """The same run through the low-level bindings."""
    ctx = wh.WhisperContext(str(MODEL), wh.WhisperContextParams())
    p = wh.WhisperFullParams()
    p.language = "en"
    ctx.full(audio, p)
    out = [
        (ctx.full_get_segment_t0(i) * 10, ctx.full_get_segment_t1(i) * 10, ctx.full_get_segment_text(i))
        for i in range(ctx.full_n_segments())
    ]
    ctx.close()
    return out


def test_matches_low_level_full(tr, audio):
    r = tr.transcribe(audio)
    assert [(round(s.start * 1000), round(s.end * 1000), s.text) for s in r.segments] == reference(audio)
    assert "ask not what your country can do for you" in r.text.lower()
    assert (r.language, r.cancelled) == ("en", False)


def test_on_segment_sees_every_segment(tr, audio):
    seen = []
    r = tr.transcribe(audio, on_segment=seen.append)
    assert seen == r.segments


def test_on_segment_exception_stops_and_reraises(tr, audio):
    def boom(seg):
        raise KeyError("stop here")

    with pytest.raises(KeyError, match="stop here"):
        tr.transcribe(audio, on_segment=boom)
    assert tr.transcribe(audio).segments  # still usable


def test_token_timestamps(tr, audio):
    r = tr.transcribe(audio, token_timestamps=True)
    seg = r.segments[0]
    assert seg.tokens
    assert "".join(t[1] for t in seg.tokens) == seg.text
    assert all(seg.start <= t[3] <= t[4] <= seg.end + 0.01 for t in seg.tokens)


def test_offset_and_duration(tr, audio):
    r = tr.transcribe(audio, offset=5.0, duration=3.0)
    assert r.segments
    assert 5.0 <= r.segments[0].start and r.segments[-1].end <= 8.0 + 0.01
    assert "Americans" not in r.text  # before the span
    assert "for your country" not in r.text  # after it
    with pytest.raises(ValueError, match="past the end"):
        tr.transcribe(audio, offset=60.0)


def test_cancel_from_another_thread(tr, audio):
    long = array.array("f", audio * 6)
    timer = threading.Timer(0.2, tr.cancel)
    timer.start()
    r = tr.transcribe(long)
    timer.join()
    assert r.cancelled
    assert not tr.transcribe(audio).cancelled  # the flag resets


@pytest.mark.parametrize(
    "kwargs",
    [
        {"language": "xx"},
        {"language": "de"},  # English-only model
        {"translate": True},
        {"n_threads": 0},
        {"best_of": 0},
        {"offset": -1.0},
    ],
)
def test_invalid_options_raise(tr, audio, kwargs):
    with pytest.raises(ValueError):
        tr.transcribe(audio, **kwargs)


def test_rejects_empty_and_wrong_dtype(tr):
    with pytest.raises(ValueError, match="empty"):
        tr.transcribe(array.array("f"))
    with pytest.raises(TypeError):
        tr.transcribe(array.array("d", [0.0] * 16000))


def test_concurrent_call_raises_in_use(tr, audio):
    inside, release = threading.Event(), threading.Event()

    def hold(seg):
        inside.set()
        release.wait(30)

    t = threading.Thread(target=tr.transcribe, args=(audio,), kwargs={"on_segment": hold})
    t.start()
    try:
        assert inside.wait(30)  # the first call is running native code
        with pytest.raises(RuntimeError, match="in use"):
            tr.transcribe(audio)
    finally:
        release.set()
        t.join()


def test_close_then_use_raises(audio):
    t = core.Transcriber(str(MODEL), use_gpu=False)
    t.close()
    assert not t.is_valid
    with pytest.raises(RuntimeError, match="closed"):
        t.transcribe(audio)


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        core.Transcriber(str(tmp_path / "missing.bin"))
