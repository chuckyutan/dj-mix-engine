"""Queue for heavy jobs: concurrency limit, one heavy at a time, seats freed on kill, children pass through"""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JOB = """
import sys, time
from dj_mix import gate
gate.MIN_FREE = 0
gate.enter(heavy=sys.argv[1] == "h", poll=0.02)
print("s", sys.argv[1], time.time(), flush=True)
time.sleep(float(sys.argv[2]))
print("e", sys.argv[1], time.time(), flush=True)
"""


@pytest.fixture
def run(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "DJ_GATE_HELD"} | {"DJ_GATE_DIR": str(tmp_path), "PYTHONPATH": str(ROOT)}
    ps = []

    def go(kind, s=0.4, **extra):
        p = subprocess.Popen([sys.executable, "-c", JOB, kind, str(s)], env=env | extra, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True)
        ps.append(p)
        return p
    yield go
    for p in ps:
        p.kill()


def test_never_more_than_three_seats_and_one_heavy(run):
    ps = [run(k) for k in "hlhllhll"]
    ev = sorted((float(t), w, k) for p in ps for w, k, t in (x.split() for x in p.communicate(timeout=30)[0].splitlines()))
    assert len(ev) == 16                       # all finish (no deadlock)
    seats = heavy = 0
    for _, w, k in ev:
        d = 1 if w == "s" else -1
        seats += d * (2 if k == "h" else 1)
        heavy += d * (k == "h")
        assert seats <= 3 and heavy <= 1


def test_seat_is_freed_when_killed(run):
    a = run("h", 60)
    assert a.stdout.readline().startswith("s")
    b = run("h", 0)
    time.sleep(0.5)
    assert b.poll() is None                    # still waiting
    a.kill()
    assert b.communicate(timeout=10)[0].count("\n") == 2


def test_child_of_a_holder_does_not_wait(run):
    a = run("h", 60)
    assert a.stdout.readline().startswith("s")
    assert run("h", 0, DJ_GATE_HELD="1").communicate(timeout=10)[0].count("\n") == 2
