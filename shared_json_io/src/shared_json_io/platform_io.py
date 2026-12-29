"""File operations shared by local workers, catalogues and checkpoints."""
import errno
import os
import time


def _fd(handle):
    return handle if isinstance(handle, int) else handle.fileno()


def _windows_lock(fd, *, release=False, wait=True):
    import msvcrt

    # The lease owner writes JSON at the start of the file. Leave it readable
    # to the other processes that inspect the running job.
    position = os.lseek(fd, 0, os.SEEK_CUR)
    try:
        os.lseek(fd, 1 << 30, os.SEEK_SET)
        if release:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            return
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if not wait:
                    raise BlockingIOError(errno.EAGAIN, "Another process holds the lock") from exc
                time.sleep(0.05)
    finally:
        os.lseek(fd, position, os.SEEK_SET)


def lock(handle, *, wait=True):
    """Take an exclusive lock until unlock or close."""
    if os.name == "nt":
        _windows_lock(_fd(handle), wait=wait)
    else:
        import fcntl
        fcntl.flock(_fd(handle), fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))


def unlock(handle):
    if os.name == "nt":
        _windows_lock(_fd(handle), release=True)
    else:
        import fcntl
        fcntl.flock(_fd(handle), fcntl.LOCK_UN)


def sync_directory(path):
    """After flushing file contents, sync the directory where supported."""
    if os.name == "nt":
        # The Windows CRT cannot open a directory for fsync.
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def detached_process_options():
    if os.name == "nt":
        import subprocess
        return {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def launch_worker(*args, **kwargs):
    """Keep the command handle for wait(), but report the actual worker PID."""
    import subprocess
    child = subprocess.Popen(*args, **kwargs)
    if os.name != "nt":
        return child
    import psutil
    try:
        worker = _redirected_worker(child, psutil.Process(child.pid))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        # A short-lived job can already have exited. The worker also records
        # its own identity on startup.
        return child
    return _WorkerHandle(child, worker) if worker is not None else child


def _redirected_worker(child, parent):
    expected = [str(arg) for arg in child.args[1:]]
    deadline = time.monotonic() + 1
    while child.poll() is None and time.monotonic() < deadline:
        for candidate in parent.children():
            if candidate.cmdline()[1:] == expected and candidate.ppid() == child.pid:
                return candidate
        time.sleep(0.025)
    return None


class _WorkerHandle:
    def __init__(self, child, worker):
        self._child = child
        self._worker = worker
        self.pid = worker.pid

    def __getattr__(self, name):
        return getattr(self._child, name)

    def kill(self):
        if self._child.poll() is None and self._worker.is_running():
            self._worker.kill()

    terminate = kill
