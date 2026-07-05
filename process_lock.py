import atexit
import os


class SingleProcessLock:
    """Hold an OS-level file lock for the lifetime of this process."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self._file = None

    def acquire(self):
        if self._file is not None:
            return

        lock_file = open(self.path, "a+b")
        if os.path.getsize(self.path) == 0:
            lock_file.write(b"\0")
            lock_file.flush()
        lock_file.seek(0)

        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (ImportError, OSError) as exc:
            lock_file.close()
            raise RuntimeError(
                "Another AI Camera application process is already running. "
                "Run this service with exactly one process; threaded requests are supported."
            ) from exc

        lock_file.seek(0)
        lock_file.truncate()
        lock_file.write(f"{os.getpid()}\n".encode("ascii"))
        lock_file.flush()
        self._file = lock_file
        atexit.register(self.release)

    def release(self):
        if self._file is None:
            return

        try:
            self._file.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        finally:
            self._file.close()
            self._file = None
