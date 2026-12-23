"""The engine's socket handoffs, with real ZeroMQ sockets and threads."""

import queue
import threading
import time

import pytest

zmq = pytest.importorskip("zmq")

from experiments.serving.qwen4_latency import request_timeline  # noqa: E402
from experiments.serving.qwen4_latency.engine_io import (  # noqa: E402
    InputHandoff,
    OutputQueue,
)

COUNT = 300


@pytest.mark.parametrize("busy", [0.0, 0.0005])
def test_requests_arrive_once_and_in_order(busy: float) -> None:
    """The engine alternates between waiting idle and working (``busy``), so the
    sockets change hands many times."""
    context = zmq.Context()
    client, server = context.socket(zmq.PUSH), context.socket(zmq.PULL)
    port = client.bind_to_random_port("tcp://127.0.0.1")
    server.connect(f"tcp://127.0.0.1:{port}")
    inputs: queue.Queue = queue.Queue()
    handoff, readers = InputHandoff(), set()

    def receive(ready):
        for socket, _ in ready:
            readers.add(threading.current_thread().name)
            inputs.put_nowait(int(socket.recv()))

    def io_thread():
        poller = zmq.Poller()
        poller.register(server, zmq.POLLIN)
        handoff.serve(poller, receive)

    threading.Thread(target=io_thread, name="io", daemon=True).start()

    def send():
        for n in range(COUNT):
            client.send(str(n).encode())
            if n % 3 == 0:
                time.sleep(0.0007)
            if n == COUNT // 2:
                time.sleep(0.03)  # longer than the engine polls

    threading.Thread(target=send, daemon=True).start()
    got = []
    while len(got) < COUNT:
        got.append(handoff.get(inputs))
        time.sleep(busy)
    assert got == list(range(COUNT))
    assert threading.current_thread().name in readers  # the engine read some itself
    assert inputs.empty()


def test_idle_engine_sees_messages_from_other_threads() -> None:
    context = zmq.Context()
    server = context.socket(zmq.PULL)
    server.bind_to_random_port("tcp://127.0.0.1")
    poller = zmq.Poller()
    poller.register(server, zmq.POLLIN)
    handoff, inputs = InputHandoff(), queue.Queue()
    threading.Thread(
        target=handoff.serve, args=(poller, lambda ready: None), daemon=True
    ).start()
    threading.Timer(0.03, inputs.put_nowait, ("wakeup",)).start()
    assert handoff.get(inputs) == "wakeup"
    with pytest.raises(queue.Empty):
        handoff.get(inputs, block=False)


def test_answers_keep_their_order_and_the_thread_ends() -> None:
    sent, senders = [], set()

    def send(items):
        for item in items:
            senders.add(threading.current_thread().name)
            time.sleep(0.0001)
            sent.append(item)

    outputs = OutputQueue()
    outputs.put_nowait((0, -1))  # before the output thread is ready
    thread = threading.Thread(target=outputs.serve, args=(send, b"dead"), name="out")
    thread.start()
    for n in range(COUNT):
        outputs.put_nowait((0, n))
    other = threading.Thread(
        target=lambda: [outputs.put_nowait((1, n)) for n in range(COUNT)]
    )
    other.start()
    for n in range(COUNT, 2 * COUNT):
        outputs.put_nowait((0, n))
    other.join()
    while outputs._waiting:
        time.sleep(0.001)
    outputs.put_nowait((2, 0))  # nothing waits: sent by this thread, at once
    assert sent[-1] == (2, 0)
    outputs.put_nowait(b"dead")
    thread.join(5)
    assert not thread.is_alive() and sent[-1] == b"dead"
    assert [n for who, n in sent[:-1] if who == 0] == list(range(-1, 2 * COUNT))
    assert [n for who, n in sent[:-1] if who == 1] == list(range(COUNT))
    assert threading.current_thread().name in senders


def test_intervals_cover_the_whole_request() -> None:
    names = request_timeline.ORDER
    stamps = [(10 + 0.01 * i, name) for i, name in enumerate(names, 1)]
    # The step that cleans up after the last answer, and a later request.
    stamps += [(10.001, "engine: scheduling"), (10.5, names[0])]
    spans = request_timeline.intervals([{"start": 10.0, "seconds": 1.0}], stamps)
    assert sum(v[0] for v in spans.values()) == pytest.approx(1.0)
    assert all(spans[name][0] == pytest.approx(0.01) for name in names)
