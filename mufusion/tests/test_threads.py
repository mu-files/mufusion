"""The engine runs with the GIL released, so other Python threads run
during a realize, and realizes on several threads run at once."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import mufusion as mu


def _image(shape, seed):
    return np.random.default_rng(seed).random(shape, dtype=np.float32)


def _difference_of_squares(lib, a, b):
    """``(a - b) * (a + b)``."""
    return (a - b) * (a + b)


def _larger_of(lib, a, b):
    """The larger of ``a - b`` and ``b * 0.5``."""
    return lib.maximum(a - b, b * np.float32(0.5))


def test_another_thread_runs_during_a_realize():
    # The helper thread waits for `go`, then records when it got to run.
    # Holding the GIL, the engine would keep it waiting until the realize
    # returned; with the GIL released it runs while the engine works.
    a, b = _image((3000, 4000), 1), _image((3000, 4000), 2)
    x, y = mu.Array(a), mu.Array(b)
    out = np.empty_like(a)
    go = threading.Event()
    ran_at = []

    def helper():
        go.wait()
        ran_at.append(time.perf_counter())

    thread = threading.Thread(target=helper)
    thread.start()
    graph = _difference_of_squares(mu, x, y)
    go.set()
    graph.realize(out=out)
    returned_at = time.perf_counter()
    thread.join()

    assert ran_at[0] < returned_at
    np.testing.assert_array_equal(out, _difference_of_squares(np, a, b))


def test_realizes_on_several_threads_match_numpy():
    pairs = [
        (_image((400 + 37 * i, 640), 10 + i), _image((400 + 37 * i, 640), 20 + i))
        for i in range(8)
    ]
    functions = [_difference_of_squares, _larger_of]

    def realize(index):
        a, b = pairs[index]
        function = functions[index % 2]
        return function(mu, mu.Array(a), mu.Array(b)).realize()

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(5):
            results = list(pool.map(realize, range(len(pairs))))
            for index, got in enumerate(results):
                a, b = pairs[index]
                np.testing.assert_array_equal(got, functions[index % 2](np, a, b))
