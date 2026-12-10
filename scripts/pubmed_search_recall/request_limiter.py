"""Process-wide request admission and independent structural fan-out."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor


class RequestLimiter:
    def __init__(self, min_interval=0, max_in_flight=4, *, clock=time.monotonic, sleep=time.sleep):
        self.condition = threading.Condition()
        self.clock, self.sleep = clock, sleep
        self.last_start = None
        self.in_flight = 0
        self.configure(min_interval, max_in_flight)

    def configure(self, min_interval, max_in_flight=None):
        if min_interval < 0 or (max_in_flight is not None and max_in_flight < 1):
            raise ValueError('delay must be nonnegative and workers positive')
        with self.condition:
            self.min_interval = min_interval
            if max_in_flight is not None:
                self.max_in_flight = max_in_flight
            self.condition.notify_all()
        return self

    def __enter__(self):
        with self.condition:
            while self.in_flight >= self.max_in_flight:
                self.condition.wait()
            if self.last_start is not None:
                delay = self.last_start + self.min_interval - self.clock()
                if delay > 0:
                    self.sleep(delay)
            self.last_start = self.clock()
            self.in_flight += 1
        return self

    def __exit__(self, *exc):
        with self.condition:
            self.in_flight -= 1
            self.condition.notify_all()


GLOBAL_LIMITER = RequestLimiter()


def shared_limiter(interval, workers=None):
    return GLOBAL_LIMITER.configure(interval, workers)


def parallel_map(function, values, workers):
    values = list(values)
    if workers == 1 or len(values) < 2:
        return [function(value) for value in values]
    # Each fan-out owns its executor; descendants never wait on their parent's pool.
    with ThreadPoolExecutor(max_workers=min(workers, len(values))) as pool:
        return list(pool.map(function, values))


class SessionPool:
    """Lease HTTP sessions exclusively, reusing connections across short-lived threads."""
    def __init__(self, factory):
        self.factory = factory
        self.lock = threading.Lock()
        self.sessions = []
        self.available = []

    def post(self, *args, **kwargs):
        with self.lock:
            if self.available:
                session = self.available.pop()
            else:
                session = self.factory()
                self.sessions.append(session)
        try:
            return session.post(*args, **kwargs)
        finally:
            with self.lock:
                self.available.append(session)

    def close(self):
        for session in self.sessions:
            session.close()
