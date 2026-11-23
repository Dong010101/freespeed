"""Regression coverage for resuming while a previous TCP port is occupied."""
import importlib.util
from pathlib import Path
import socket
import threading
import time

import pytest


spec = importlib.util.spec_from_file_location(
    'speed_coordinator', Path(__file__).parents[1] / 'scripts/start_libero_speed_limits.py')
coordinator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coordinator)


def test_waits_for_port_release_before_resuming():
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen()
    port = listener.getsockname()[1]
    observed = threading.Event()
    result = []
    thread = threading.Thread(target=lambda: result.append(coordinator.wait_for_port_release(
        port, timeout_s=2, poll_s=.01, report=lambda _: observed.set())))
    thread.start()
    try:
        assert observed.wait(1)
        assert not result
    finally:
        listener.close()
        thread.join(3)
    assert not thread.is_alive()
    assert result[0]['port'] == port
    assert result[0]['waited_s'] > 0


def test_timeout_leaves_other_listener_available():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(TimeoutError, match='no process was interrupted'):
            coordinator.wait_for_port_release(port, timeout_s=.03, poll_s=.01)
        with socket.create_connection(('127.0.0.1', port), timeout=1) as client:
            peer, _ = listener.accept()
            peer.close()
