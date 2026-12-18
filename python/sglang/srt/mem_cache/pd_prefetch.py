"""Rank-local scheduling of the sole synchronous Mooncake GET producer."""
from contextlib import contextmanager
from queue import Queue


class PrefetchQueue(Queue):
    def __init__(self, publish):
        super().__init__()
        self.publish = publish
        self.wanted = None
        self.active = None
        self.burst = 0

    def select(self, request_id):
        with self.mutex:
            if self.wanted != request_id:
                self.wanted = request_id
                if self.active is not None:
                    self.publish(self.active == request_id)

    def _get(self):
        # Queue holds mutex. Bound priority bursts so old requests progress.
        if self.wanted is not None and self.burst < 8:
            for i, op in enumerate(self.queue):
                if op is not None and op.request_id == self.wanted:
                    del self.queue[i]
                    self.burst += 1
                    return op
        self.burst = 0
        return super()._get()

    @contextmanager
    def serving(self, operation):
        with self.mutex:
            self.active = operation.request_id
            self.publish(self.active == self.wanted)
        try:
            yield
        finally:
            with self.mutex:
                self.publish(False)
                self.active = None
