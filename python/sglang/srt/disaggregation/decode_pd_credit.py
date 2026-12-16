"""Decode forward/HiSparse reason arbitration for PD credit control."""

from __future__ import annotations

import logging
import queue
import threading
import time
from contextlib import contextmanager


logger = logging.getLogger(__name__)


class DecodePdCredit:
    """Track overlapping Decode steps and grant PD only when all are complete."""

    def __init__(
        self,
        controller,
        session_id,
        *,
        grant_bytes,
        valid_for_ms,
        poll_interval=0.001,
        gpu_id=None,
    ):
        if grant_bytes <= 0 or valid_for_ms <= 0 or poll_interval <= 0:
            raise ValueError("grant_bytes/valid_for_ms/poll_interval must be positive")
        self.controller = controller
        self.session_id = session_id
        self.grant_bytes = grant_bytes
        self.valid_for_ms = valid_for_ms
        self.poll_interval = poll_interval
        self.gpu_id = gpu_id
        self._lock = threading.RLock()
        self._forward_steps = set()
        self._swap_out_steps = set()
        self._next_step = 0
        self._blocked = False
        self._closed = False
        self._completions = queue.Queue()
        self._refresh_stop = threading.Event()
        self._lease_refresher = None
        self._watcher = threading.Thread(
            target=self._watch_completions,
            name="DecodePdCreditCompletion",
            daemon=True,
        )
        self._watcher.start()

    def start(self):
        reset = getattr(self.controller, "reset", None)
        if reset is not None:
            reset(self.session_id)
        with self._lock:
            self._blocked = True
            self._sync_block_state()
        if self._lease_refresher is None:
            self._lease_refresher = threading.Thread(
                target=self._lease_refresh_loop,
                name="DecodePdCreditLease",
                daemon=True,
            )
            self._lease_refresher.start()

    def _new_step(self):
        self._next_step += 1
        return self._next_step

    def enter_forward(self):
        with self._lock:
            step = self._new_step()
            self._forward_steps.add(step)
            self._sync_block_state()
            return step

    @contextmanager
    def forward_window(self):
        step = self.enter_forward()
        try:
            yield step
        except BaseException:
            self.abort_forward(step)
            raise
        else:
            import torch

            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())
            self.complete_forward(step, event)

    def complete_forward(self, step, event):
        self._completions.put(("forward", step, event))

    def abort_forward(self, step):
        with self._lock:
            self._forward_steps.discard(step)
            self._sync_block_state()

    def enter_swap_out(self):
        with self._lock:
            step = self._new_step()
            self._swap_out_steps.add(step)
            self._sync_block_state()
            return step

    def complete_swap_out(self, step, event):
        self._completions.put(("swap_out", step, event))

    def abort_swap_out(self, step):
        with self._lock:
            self._swap_out_steps.discard(step)
            self._sync_block_state()

    def refresh_lease(self):
        with self._lock:
            if not self._blocked:
                self.controller.grant(
                    self.session_id, self.grant_bytes, self.valid_for_ms
                )

    def _lease_refresh_loop(self):
        interval = self.valid_for_ms / 3000.0
        while not self._refresh_stop.wait(interval):
            try:
                self.refresh_lease()
            except Exception as exc:
                logger.warning("Decode PD credit lease refresh failed: %s", exc)

    def _sync_block_state(self):
        should_block = bool(self._forward_steps or self._swap_out_steps)
        if should_block and not self._blocked:
            logger.info(
                "Decode PD credit REVOKE: target=%s forward=%s swap_out=%s",
                self.session_id,
                len(self._forward_steps),
                len(self._swap_out_steps),
            )
            self.controller.revoke(self.session_id)
            self._blocked = True
        elif not should_block and self._blocked:
            logger.info(
                "Decode PD credit GRANT: target=%s bytes=%s valid_ms=%s",
                self.session_id,
                self.grant_bytes,
                self.valid_for_ms,
            )
            self.controller.grant(
                self.session_id, self.grant_bytes, self.valid_for_ms
            )
            self._blocked = False

    def _watch_completions(self):
        if self.gpu_id is not None:
            import torch

            torch.cuda.set_device(self.gpu_id)
        while True:
            kind, step, event = self._completions.get()
            if kind == "stop":
                return
            try:
                while not event.query():
                    if self._closed:
                        return
                    time.sleep(self.poll_interval)
            except Exception as exc:
                logger.warning("Decode PD credit completion query failed: %s", exc)
                kind = "abort"
            with self._lock:
                if kind == "forward":
                    self._forward_steps.discard(step)
                elif kind == "swap_out":
                    self._swap_out_steps.discard(step)
                else:
                    self._forward_steps.discard(step)
                    self._swap_out_steps.discard(step)
                try:
                    self._sync_block_state()
                except Exception as exc:
                    logger.warning("Decode PD credit state update failed: %s", exc)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._refresh_stop.set()
            self._completions.put(("stop", None, None))
        if self._lease_refresher is not None:
            self._lease_refresher.join()
        self._watcher.join()
        self.controller.close()

    def snapshot(self):
        with self._lock:
            return {
                "forward_steps": sorted(self._forward_steps),
                "swap_out_steps": sorted(self._swap_out_steps),
                "blocked": self._blocked,
                "closed": self._closed,
            }
