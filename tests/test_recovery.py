import json
import os
import subprocess
import sys

import pytest

from polytopia_fairness import recover


@pytest.mark.parametrize(
    ("timeout", "stale", "message"),
    [(0.1, 60, "wall-clock"), (60, 0.1, "stopped reporting")],
)
def test_external_watchdog_terminates_a_stuck_child(tmp_path, monkeypatch, timeout, stale, message):
    original = subprocess.Popen
    children = []

    def stuck_child(args, **kwargs):
        process = original([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(recover.subprocess, "Popen", stuck_child)
    with pytest.raises(TimeoutError, match=message):
        recover.supervised_worker(tmp_path / "task.json", "cpu", timeout, stale)
    assert children[0].poll() is not None


def test_live_current_writer_is_refused_even_with_an_older_stopped_pid(tmp_path):
    path = tmp_path / "manifest.json"
    original = json.dumps({"status": "running", "execution": {"writer_pid": os.getpid()}})
    path.write_text(original)
    with pytest.raises(ValueError, match="does not match"):
        recover.resume(tmp_path, stopped_pid=os.getpid() + 1)
    with pytest.raises(ValueError, match="still alive"):
        recover.resume(tmp_path, stopped_pid=os.getpid())
    assert path.read_text() == original
