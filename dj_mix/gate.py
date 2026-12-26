"""Queue for heavy jobs, shared by every session on this machine.

Sessions cannot see each other's load, so each job takes seats before it starts.
There are 3 seats. Light analysis takes 1; full renders and long-file checks (heavy) take 2, and only one heavy job runs at a time.
When free memory is low, a job waits for it to recover even after getting its seats. Seats are freed when the process ends, even if killed.

    from dj_mix import gate
    gate.enter()             # analysis etc.
    gate.enter(heavy=True)   # full renders, mastering, long-file checks

    python -m dj_mix.gate    # who holds the seats right now
"""
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

DIR = Path(os.environ.get("DJ_GATE_DIR", Path.home() / ".cache/dj-mix-gate"))
SEATS = 3
MIN_FREE = 15          # free memory in %; do not start while below this
MEMORY_WAIT_S = 600    # if another app is the cause, waiting will not help, so start after this long
_held = []


def free_memory():
    try:
        return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "kern.memorystatus_level"]))
    except (OSError, ValueError, subprocess.SubprocessError):
        return 100


def _try(name):
    f = open(DIR / name, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return False
    f.truncate(0)
    f.write(f"{os.getpid()} {' '.join(sys.argv)[:150]}")
    f.flush()
    _held.append(f)
    return True


def _say(text):
    print(f"[queued / 順番待ち] {text}", file=sys.stderr, flush=True)


def enter(heavy=False, poll=1.0):
    """Take seats. Later calls, and children of a process that holds seats, pass straight through."""
    if _held or os.environ.get("DJ_GATE_HELD"):
        return
    DIR.mkdir(parents=True, exist_ok=True)
    if os.nice(0) < 10:
        os.nice(10 - os.nice(0))           # interactive use comes first
    t0, told = time.time(), 0.0
    # The heavy lock is taken first, so at most one job ever waits while holding a seat (no deadlock)
    want = (["heavy"] if heavy else []) + [None] * (2 if heavy else 1)
    for w in want:
        while not (_try(w) if w else any(_try(f"seat{i}") for i in range(SEATS))):
            if time.time() - told > 60:
                _say(f"waiting for other heavy jobs to finish ({time.time() - t0:.0f}s). This is not a hang; do not start a second copy")
                told = time.time()
            time.sleep(poll)
    t1 = time.time()
    while free_memory() < MIN_FREE and time.time() - t1 < MEMORY_WAIT_S:
        if time.time() - told > 60:
            _say(f"waiting because free memory is at {free_memory()}%")
            told = time.time()
        time.sleep(max(poll, 2))
    os.environ["DJ_GATE_HELD"] = "1"


def status():
    rows = []
    for n in ["heavy"] + [f"seat{i}" for i in range(SEATS)]:
        try:
            f = open(DIR / n)
        except FileNotFoundError:
            rows.append((n, ""))
            continue
        with f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                rows.append((n, ""))
            except BlockingIOError:
                rows.append((n, f.read()))
    return rows


def main():
    for n, who in status():
        print(f"{n:6s} {who or 'free'}")
    print(f"free memory {free_memory()}%  load {os.getloadavg()[0]:.1f} ({os.cpu_count()} cores)")


if __name__ == "__main__":
    main()
