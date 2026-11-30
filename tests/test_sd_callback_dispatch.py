"""sd's process-wide progress and log hooks dispatch to the context generating on the calling thread."""

import gc
import os
import threading

import pytest

pytest.importorskip("inferna.sd")

from inferna.sd import SDContext, SDContextParams, set_log_callback, set_progress_callback

MODEL_PATH = "models/sd_xl_turbo_1.0.q8_0.gguf"
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason=f"Model not found at {MODEL_PATH}")


def _ctx():
    params = SDContextParams()
    params.model_path = MODEL_PATH
    params.n_threads = 4
    return SDContext(params)


def _generate(ctx, steps):
    ctx.generate(prompt="a red cube", width=128, height=128, seed=42, sample_steps=steps, cfg_scale=1.0)


@pytest.fixture(scope="module")
def pair():
    a, b = _ctx(), _ctx()
    yield a, b
    for c in (a, b):
        c.set_progress_callback(None)
        c.set_log_callback(None)
        c.close()
    set_progress_callback(None)
    set_log_callback(None)
    del a, b
    gc.collect()


def test_context_callback_takes_precedence_over_module(pair):
    a, _ = pair
    module_events, ctx_events = [], []
    set_progress_callback(lambda *e: module_events.append(e))
    a.set_progress_callback(lambda *e: ctx_events.append(e))
    try:
        _generate(a, 2)
    finally:
        a.set_progress_callback(None)
    assert ctx_events and not module_events
    assert {e[1] for e in ctx_events} >= {2}  # (step, steps, time)

    _generate(a, 2)  # cleared: the module callback receives it again
    set_progress_callback(None)
    assert module_events


def test_two_threads_each_see_their_own_events(pair):
    a, b = pair
    events = {"a": [], "b": []}
    logs = {"a": [], "b": []}
    a.set_progress_callback(lambda *e: events["a"].append(e[1]))
    b.set_progress_callback(lambda *e: events["b"].append(e[1]))
    a.set_log_callback(lambda level, text: logs["a"].append(text))
    b.set_log_callback(lambda level, text: logs["b"].append(text))
    try:
        threads = [threading.Thread(target=_generate, args=(a, 2)), threading.Thread(target=_generate, args=(b, 3))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        for c in (a, b):
            c.set_progress_callback(None)
            c.set_log_callback(None)
    # step totals identify the context: a samples 2 steps, b 3. A first run also
    # reports the context's own loading progress, with other totals.
    assert 2 in events["a"] and 3 not in events["a"]
    assert 3 in events["b"] and 2 not in events["b"]
    assert logs["a"] and logs["b"]


def test_generation_without_callbacks(pair):
    a, _ = pair
    a.set_progress_callback(None)
    set_progress_callback(None)
    _generate(a, 1)  # the hooks are uninstalled; sd prints its own progress bar
