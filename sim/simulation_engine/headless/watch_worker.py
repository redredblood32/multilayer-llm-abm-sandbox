"""Detached watcher process. Single-owner lock spans its full lifetime."""
from __future__ import annotations

import argparse
import os
import signal
import time
from filelock import FileLock, Timeout
from .atomic_io import atomic_write_json
from . import watcher


def wait_for_next_poll(payload, generation, stopping, *, clock=time.monotonic, sleep=time.sleep):
    """Cheap stop/fencing reads each second; expensive monitoring stays at 30s."""
    deadline = clock() + watcher.POLL_SECONDS
    while not stopping() and clock() < deadline:
        try:
            control = watcher._read(payload)
        except (OSError, ValueError, RuntimeError):
            return False
        if not control or not control['enabled'] or control['generation'] != generation:
            return False
        sleep(min(1, max(0, deadline-clock())))
    return not stopping()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-root', required=True)
    parser.add_argument('--project-id', required=True)
    parser.add_argument('--attempt-id', required=True)
    parser.add_argument('--generation', required=True, type=int)
    parser.add_argument('--instance-id', required=True)
    args = parser.parse_args()
    _, _, payload = watcher._run(args.runtime_root, args.project_id, args.attempt_id)
    folder = watcher._folder(payload)
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    try:
        with FileLock(str(folder/'process.lock'), timeout=5):
            errors = 0
            while not stopping:
                try:
                    running = watcher.tick(args.runtime_root, args.project_id, args.attempt_id, args.generation)
                    errors = 0
                except watcher.WatcherRecoveryRefused:
                    running = True
                except Exception as exc:
                    errors += 1
                    from . import api
                    with api._active_lock(args.runtime_root, args.project_id):
                        control = watcher._read(payload)
                        if not control or control['generation'] != args.generation:
                            break
                        control['issue'] = f'Watcher could not inspect/recover the run: {exc}'
                        watcher._write(payload, control)
                    running = errors < 6
                atomic_write_json(folder/'heartbeat.json', dict(at=time.time(), pid=os.getpid(),
                    generation=args.generation, instance_id=args.instance_id,
                    state='monitoring' if running and not stopping else 'stopped'))
                if not running:
                    break
                # Check stop intent every second without doing another expensive poll.
                if not wait_for_next_poll(payload, args.generation, lambda: stopping):
                    break
            atomic_write_json(folder/'heartbeat.json', dict(at=time.time(), pid=os.getpid(),
                generation=args.generation, instance_id=args.instance_id, state='stopped'))
    except Timeout:
        from . import api
        with api._active_lock(args.runtime_root, args.project_id):
            control = watcher._read(payload)
            if control and control['generation'] == args.generation:
                control['issue'] = 'Watcher could not acquire exclusive process ownership; toggle it to retry.'
                watcher._write(payload, control)
        return 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
