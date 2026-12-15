"""Chunked Decode-credit admission for Prefill-initiated Mooncake WRITEs."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass


logger = logging.getLogger(__name__)


@dataclass
class _CreditState:
    epoch: int = -1
    remaining_bytes: int = 0
    expires_at: float = 0.0
    revoked: bool = True


class PdCreditGate:
    """Apply epoch/byte/lease credit before each bounded PD WRITE chunk.

    New targets start blocked. Credit is reserved before calling Mooncake and
    is not refunded on transfer failure, which is conservative on retries.
    Existing local EP pause remains an independent downstream gate.
    """

    def __init__(
        self, *, chunk_bytes=4 * 1024 * 1024, max_block_seconds=5.0,
        allow_unlisted=False,
    ):
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        if max_block_seconds <= 0:
            raise ValueError("max_block_seconds must be positive")
        self.chunk_bytes = int(chunk_bytes)
        self.max_block_seconds = float(max_block_seconds)
        self.allow_unlisted = allow_unlisted
        self._condition = threading.Condition(threading.RLock())
        self._states = {}
        self._fail_open_count = 0

    def register_target(self, session_id):
        with self._condition:
            self._states.setdefault(session_id, _CreditState())

    def reset(self, session_id):
        with self._condition:
            self._states[session_id] = _CreditState()
            self._condition.notify_all()

    def grant(self, session_id, epoch, credit_bytes, valid_for_seconds):
        if epoch < 0 or credit_bytes <= 0 or valid_for_seconds <= 0:
            raise ValueError("epoch/credit_bytes/valid_for_seconds must be positive")
        with self._condition:
            state = self._states.setdefault(session_id, _CreditState())
            if epoch <= state.epoch:
                return False
            state.epoch = epoch
            state.remaining_bytes = int(credit_bytes)
            state.expires_at = time.monotonic() + float(valid_for_seconds)
            state.revoked = False
            self._condition.notify_all()
            return True

    def revoke(self, session_id, epoch):
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        with self._condition:
            state = self._states.setdefault(session_id, _CreditState())
            if epoch <= state.epoch:
                return False
            state.epoch = epoch
            state.remaining_bytes = 0
            state.expires_at = 0.0
            state.revoked = True
            self._condition.notify_all()
            return True

    def _reserve(self, session_id, requested):
        with self._condition:
            deadline = time.monotonic() + self.max_block_seconds
            while True:
                if self.allow_unlisted and session_id not in self._states:
                    return requested
                state = self._states.setdefault(session_id, _CreditState())
                now = time.monotonic()
                if not state.revoked and now < state.expires_at:
                    if state.remaining_bytes > 0:
                        amount = min(requested, state.remaining_bytes)
                        state.remaining_bytes -= amount
                        return amount
                remaining = deadline - now
                if remaining <= 0:
                    self._fail_open_count += 1
                    logger.warning(
                        "PD credit gate fail-open: target=%s epoch=%s requested=%s",
                        session_id,
                        state.epoch,
                        requested,
                    )
                    return requested
                self._condition.wait(min(remaining, 0.05))

    def _write_chunks(self, session_id, buffers, peer_addresses, lengths, write_chunk):
        if not (len(buffers) == len(peer_addresses) == len(lengths)):
            raise ValueError("PD buffer/address/length lists must have equal lengths")
        for buffer, peer_address, length in zip(buffers, peer_addresses, lengths):
            if length < 0:
                raise ValueError("PD chunk length must be non-negative")
            offset = 0
            while offset < length:
                amount = self._reserve(
                    session_id, min(self.chunk_bytes, length - offset)
                )
                rc = write_chunk(
                    session_id,
                    [buffer + offset],
                    [peer_address + offset],
                    [amount],
                )
                if rc < 0:
                    return rc
                offset += amount
        return 0

    def transfer_sync_write(self, engine, session_id, buffer, peer_address, length):
        return self._write_chunks(
            session_id,
            [buffer],
            [peer_address],
            [length],
            lambda session, buffers, addresses, lengths: engine.transfer_sync_write(
                session, buffers[0], addresses[0], lengths[0]
            ),
        )

    def batch_transfer_sync_write(
        self, engine, session_id, buffers, peer_addresses, lengths
    ):
        return self._write_chunks(
            session_id,
            buffers,
            peer_addresses,
            lengths,
            engine.batch_transfer_sync_write,
        )

    def snapshot(self, session_id=None):
        with self._condition:
            if session_id is not None:
                state = self._states.get(session_id, _CreditState())
                return {
                    "epoch": state.epoch,
                    "remaining_bytes": state.remaining_bytes,
                    "expires_at": state.expires_at,
                    "revoked": state.revoked,
                    "fail_open_count": self._fail_open_count,
                }
            return {
                key: {
                    "epoch": value.epoch,
                    "remaining_bytes": value.remaining_bytes,
                    "expires_at": value.expires_at,
                    "revoked": value.revoked,
                }
                for key, value in self._states.items()
            } | {"fail_open_count": self._fail_open_count}
