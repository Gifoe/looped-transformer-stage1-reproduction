"""Supervise only this project's scorer while the primary workflow has priority."""

from argparse import ArgumentParser
from pathlib import Path
import signal
import subprocess
import sys
import time

from watch_huginn_priority import cmdline, primary_gpu_pids, sample_primary


def primary_has_headroom():
    pids = primary_gpu_pids()
    return not pids or sum(value >= 90 for value in sample_primary(pids)) < 2


def stop_owned_child(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.send_signal(signal.SIGCONT)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def supervise(command):
    scorer = guard = None
    stopped = None

    def request_stop(signum, _frame):
        nonlocal stopped
        stopped = signum

    for signum in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, request_stop)
    try:
        scorer = subprocess.Popen(command)
        expected = b"run_huginn_confirmation.py\0score\0"
        until = time.monotonic() + 5
        while expected not in cmdline(scorer.pid) and time.monotonic() < until and stopped is None:
            if scorer.poll() is not None:
                return scorer.returncode
            time.sleep(.05)
        if stopped is not None:
            return 128 + stopped
        if expected not in cmdline(scorer.pid):
            raise RuntimeError("Could not identify the owned worker before starting its GPU guard")
        watcher = Path(__file__).with_name("watch_huginn_priority.py")
        guard = subprocess.Popen([sys.executable, "-u", str(watcher), str(scorer.pid)])
        print(f"Owned GPU scorer PID {scorer.pid}; priority guard PID {guard.pid}", flush=True)
        while stopped is None:
            if scorer.poll() is not None:
                return scorer.returncode
            if guard.poll() is not None:
                if scorer.poll() is not None:
                    return scorer.returncode
                raise RuntimeError("Priority guard exited while the owned scorer was live")
            time.sleep(1)
        return 128 + stopped
    finally:
        stop_owned_child(guard)
        stop_owned_child(scorer)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--primary-idle", action="store_true")
    parser.add_argument("command", nargs="+")
    # The standalone probe is used before a worker acquires the device.
    if sys.argv[1:] == ["--primary-idle"]:
        sys.exit(0 if primary_has_headroom() else 75)
    args = parser.parse_args()
    if args.primary_idle:
        parser.error("The headroom probe takes no command")
    sys.exit(supervise(args.command))
