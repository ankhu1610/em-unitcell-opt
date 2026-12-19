"""Process-scoped Windows sleep prevention for the isolated recovery job."""
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import os
from queue import SimpleQueue
from threading import Event, Thread

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def set_execution_state(flags):
    if os.name != "nt":
        raise OSError("The Case1 recovery awake request requires Windows")
    api = ctypes.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
    api.argtypes = [ctypes.c_uint]
    api.restype = ctypes.c_uint
    if not api(flags):
        raise ctypes.WinError(ctypes.get_last_error())


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def keep_awake(max_seconds, request=set_execution_state, *, state=None):
    """Acquire and release the Windows execution state on the same thread."""
    if state is None:
        state = {}
    state.update(
        acquired=False, acquired_at_utc=None, released=False, released_at_utc=None,
        expired=False, expired_at_utc=None, activation_error=None, release_error=None,
    )
    stop = Event()
    ready = SimpleQueue()
    release_errors = []

    def own_request():
        try:
            request(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
        except Exception as exc:
            state["activation_error"] = repr(exc)
            ready.put(exc)
            return
        state.update(acquired=True, acquired_at_utc=utc_now())
        ready.put(None)
        try:
            if not stop.wait(max_seconds):
                state.update(expired=True, expired_at_utc=utc_now())
        finally:
            try:
                request(ES_CONTINUOUS)
            except Exception as exc:
                state["release_error"] = repr(exc)
                release_errors.append(exc)
            else:
                state.update(released=True, released_at_utc=utc_now())

    owner = Thread(target=own_request, name="case1-recovery-awake", daemon=True)
    owner.start()
    body_error = None
    try:
        error = ready.get()
        if error is not None:
            raise error
        yield state
    except BaseException as exc:
        body_error = exc
        raise
    finally:
        stop.set()
        owner.join()
        if release_errors:
            release_error = release_errors[0]
            if body_error is None:
                raise release_error
            body_error.add_note(f"Windows awake request release also failed: {release_error!r}")
