import json
import time

from scripts.deployment.t2_observation_receiver import ObservationReceiver
import zmq


def packet(seq, topic=b"t2.state"):
    return [
        topic,
        json.dumps({"protocol": "booster.t2.data.v3", "kind": "state", "seq": seq}).encode(),
    ]


def receive_until(receiver, predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    collected = []
    while time.monotonic() < deadline:
        receiver.wait(0.02)
        items, _dropped = receiver.take(100)
        collected.extend(items)
        if predicate(collected):
            return collected
    raise AssertionError(f"Receiver timed out: {collected}")


def test_background_receiver_drains_while_consumer_is_busy_and_preserves_topics():
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    receiver = ObservationReceiver(f"tcp://127.0.0.1:{port}")
    receiver.start()
    try:
        time.sleep(0.15)
        for seq in range(20):
            publisher.send_multipart(packet(seq))
        publisher.send_multipart(packet(21, b"t2.feedback.hand"))
        time.sleep(0.1)
        items = receive_until(receiver, lambda items: len(items) == 21)
        assert [item.frame["seq"] for item in items] == [*range(20), 21]
        assert items[-1].topic == b"t2.feedback.hand"
        assert all(item.wall_ns > 0 and item.monotonic_ns > 0 for item in items)
    finally:
        receiver.close()
        publisher.close(0)
        context.term()


def test_receiver_prefers_inference_stream_and_switches_to_full_stream_for_history():
    context = zmq.Context()
    full, sampled = context.socket(zmq.PUB), context.socket(zmq.PUB)
    full_port = full.bind_to_random_port("tcp://127.0.0.1")
    sampled_port = sampled.bind_to_random_port("tcp://127.0.0.1")
    receiver = ObservationReceiver(
        f"tcp://127.0.0.1:{full_port}", f"tcp://127.0.0.1:{sampled_port}"
    )
    receiver.start()
    try:
        time.sleep(0.15)
        sampled.send_multipart(packet(1))
        assert receive_until(receiver, lambda items: bool(items))[0].frame["seq"] == 1
        receiver.require_history()
        time.sleep(0.15)
        full.send_multipart(packet(2))
        assert receive_until(receiver, lambda items: bool(items))[0].frame["seq"] == 2
    finally:
        receiver.close()
        full.close(0)
        sampled.close(0)
        context.term()


def test_receiver_falls_back_if_preferred_channel_is_unavailable():
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    receiver = ObservationReceiver(
        f"tcp://127.0.0.1:{port}", "tcp://127.0.0.1:1", probe_timeout_s=0.05
    )
    receiver.start()
    try:
        time.sleep(0.2)
        publisher.send_multipart(packet(5))
        assert receive_until(receiver, lambda items: bool(items))[0].frame["seq"] == 5
    finally:
        receiver.close()
        publisher.close(0)
        context.term()


def test_receiver_bounds_buffer_and_reports_drops():
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    receiver = ObservationReceiver(f"tcp://127.0.0.1:{port}", capacity=8)
    receiver.start()
    try:
        time.sleep(0.15)
        for seq in range(12):
            publisher.send_multipart(packet(seq))
            time.sleep(0.01)
        time.sleep(0.05)
        items, dropped = receiver.take(100)
        assert dropped == 4
        assert [item.frame["seq"] for item in items] == list(range(4, 12))
        assert receiver.take(100) == ([], 0)
    finally:
        receiver.close()
        publisher.close(0)
        context.term()


def wait_for_endpoint(receiver, endpoint, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        receiver.wait(0.01)
        if receiver.active_endpoint == endpoint:
            return
        time.sleep(0.01)
    raise AssertionError(f"Expected {endpoint}, got {receiver.active_endpoint}")


def test_late_inference_publisher_recovers_after_startup_fallback_and_discards_full_backlog():
    context = zmq.Context()
    full, sampled = context.socket(zmq.PUB), context.socket(zmq.PUB)
    full_port = full.bind_to_random_port("tcp://127.0.0.1")
    sampled_port = sampled.bind_to_random_port("tcp://127.0.0.1")
    full_endpoint, sampled_endpoint = (
        f"tcp://127.0.0.1:{full_port}",
        f"tcp://127.0.0.1:{sampled_port}",
    )
    sampled.unbind(sampled_endpoint)
    receiver = ObservationReceiver(full_endpoint, sampled_endpoint, probe_timeout_s=0.05)
    receiver.start()
    try:
        wait_for_endpoint(receiver, full_endpoint)
        time.sleep(0.15)
        full.send_multipart(packet(1))
        assert receive_until(receiver, bool)[0].frame["seq"] == 1
        full.send_multipart(packet(2))
        deadline = time.monotonic() + 3.0
        while receiver.pending_count == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert receiver.pending_count == 1
        sampled.bind(sampled_endpoint)
        deadline = time.monotonic() + 3.0
        while receiver.active_endpoint != sampled_endpoint and time.monotonic() < deadline:
            sampled.send_multipart(packet(10))
            time.sleep(0.02)
        wait_for_endpoint(receiver, sampled_endpoint)
        full.send_multipart(packet(999))
        time.sleep(0.05)
        items, _dropped = receiver.take(100)
        assert items and all(item.frame["seq"] == 10 for item in items)
    finally:
        receiver.close()
        full.close(0)
        sampled.close(0)
        context.term()


def test_both_bridge_ports_can_start_after_model_selection_without_receiver_restart():
    context = zmq.Context()
    full, sampled = context.socket(zmq.PUB), context.socket(zmq.PUB)
    full_endpoint = f"tcp://127.0.0.1:{full.bind_to_random_port('tcp://127.0.0.1')}"
    sampled_endpoint = f"tcp://127.0.0.1:{sampled.bind_to_random_port('tcp://127.0.0.1')}"
    full.unbind(full_endpoint)
    sampled.unbind(sampled_endpoint)
    receiver = ObservationReceiver(full_endpoint, sampled_endpoint, probe_timeout_s=0.05)
    receiver.start()
    try:
        wait_for_endpoint(receiver, full_endpoint)
        receiver.wait(0.1)
        assert receiver.take(100) == ([], 0)
        assert receiver._thread.is_alive()
        full.bind(full_endpoint)
        sampled.bind(sampled_endpoint)
        deadline = time.monotonic() + 3.0
        while receiver.active_endpoint != sampled_endpoint and time.monotonic() < deadline:
            full.send_multipart(packet(1))
            sampled.send_multipart(packet(10))
            time.sleep(0.02)
        wait_for_endpoint(receiver, sampled_endpoint)
        items = receive_until(receiver, bool)
        assert all(item.frame["seq"] == 10 for item in items)
    finally:
        receiver.close()
        full.close(0)
        sampled.close(0)
        context.term()


def test_camera_only_or_malformed_inference_packets_do_not_trigger_promotion():
    context = zmq.Context()
    full, sampled = context.socket(zmq.PUB), context.socket(zmq.PUB)
    full_endpoint = f"tcp://127.0.0.1:{full.bind_to_random_port('tcp://127.0.0.1')}"
    sampled_endpoint = f"tcp://127.0.0.1:{sampled.bind_to_random_port('tcp://127.0.0.1')}"
    receiver = ObservationReceiver(full_endpoint, sampled_endpoint, probe_timeout_s=0.05)
    receiver.start()
    try:
        wait_for_endpoint(receiver, full_endpoint)
        time.sleep(0.15)
        sampled.send_multipart([b"t2.state", b"invalid JSON"])
        sampled.send_multipart(packet(1, b"t2.camera"))
        full.send_multipart(packet(20))
        items = receive_until(receiver, bool)
        assert items[0].frame["seq"] == 20
        assert receiver.active_endpoint == full_endpoint
    finally:
        receiver.close()
        full.close(0)
        sampled.close(0)
        context.term()


def test_history_requirement_prevents_late_inference_promotion():
    context = zmq.Context()
    full, sampled = context.socket(zmq.PUB), context.socket(zmq.PUB)
    full_endpoint = f"tcp://127.0.0.1:{full.bind_to_random_port('tcp://127.0.0.1')}"
    sampled_endpoint = f"tcp://127.0.0.1:{sampled.bind_to_random_port('tcp://127.0.0.1')}"
    receiver = ObservationReceiver(full_endpoint, sampled_endpoint, probe_timeout_s=0.05)
    receiver.start()
    try:
        wait_for_endpoint(receiver, full_endpoint)
        receiver.require_history()
        time.sleep(0.15)
        sampled.send_multipart(packet(10))
        full.send_multipart(packet(20))
        items = receive_until(receiver, bool)
        assert all(item.frame["seq"] == 20 for item in items)
        assert receiver.active_endpoint == full_endpoint
    finally:
        receiver.close()
        full.close(0)
        sampled.close(0)
        context.term()
