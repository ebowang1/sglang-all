"""Runtime wiring for Prefill PD credit agents and Decode controllers."""

from __future__ import annotations

import atexit
import logging
import threading

from sglang.srt.disaggregation.decode_pd_credit import DecodePdCredit
from sglang.srt.disaggregation.pd_credit_control import (
    PdCreditAgent,
    PdCreditController,
)
from sglang.srt.disaggregation.pd_credit_gate import PdCreditGate


logger = logging.getLogger(__name__)
_AGENTS = {}
_lock = threading.RLock()


def validate_config(args):
    if not args.enable_pd_rdma_credit:
        return
    if args.disaggregation_mode not in ("prefill", "decode"):
        raise ValueError("PD credit requires a disaggregated Prefill or Decode worker")
    if args.disaggregation_transfer_backend != "mooncake":
        raise ValueError("PD credit requires Mooncake PD transfer")
    if args.pd_credit_port <= 0:
        raise ValueError("pd_credit_port must be positive")
    if args.disaggregation_mode == "decode" and not args.pd_credit_targets:
        raise ValueError("PD credit Decode requires --pd-credit-targets")


def parse_targets(value):
    if isinstance(value, str):
        value = value.split(",")
    targets = []
    for item in value or []:
        item = item.strip()
        if not item:
            continue
        try:
            host, port_text = item.rsplit(":", 1)
            port = int(port_text)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid PD credit target {item!r}; expected host:port") from exc
        if not host or port <= 0:
            raise ValueError(f"Invalid PD credit target {item!r}; expected host:port")
        targets.append((host, port))
    if not targets:
        raise ValueError("PD credit targets must not be empty")
    return targets


def ensure_prefill_agent(kv_manager, bind_host, base_port):
    engine = kv_manager.engine
    with _lock:
        existing = _AGENTS.get(id(engine))
        if existing is not None:
            return existing[0]
        gate = PdCreditGate(allow_unlisted=True)
        agent = PdCreditAgent(gate, host=bind_host, port=base_port + engine.gpu_id)
        engine.set_pd_credit_gate(gate)
        _AGENTS[id(engine)] = (gate, agent, engine)
        logger.info("PD credit agent listening on %s", agent.address)
        return gate


def register_decode_session(kv_manager, session_id):
    gate = getattr(kv_manager.engine, "pd_credit_gate", None)
    if gate is not None:
        gate.register_target(session_id)


def create_decode_credit(kv_manager, targets, *, grant_bytes=64 * 1024 * 1024, valid_for_ms=1000):
    session_id = kv_manager.get_session_id()
    controller = PdCreditController()
    for host, port in parse_targets(targets):
        controller.register_target(session_id, host, port)
    credit = DecodePdCredit(
        controller,
        session_id,
        grant_bytes=grant_bytes,
        valid_for_ms=valid_for_ms,
        gpu_id=kv_manager.kv_args.gpu_id,
    )
    atexit.register(credit.close)
    return credit


def close_all():
    with _lock:
        agents = list(_AGENTS.values())
        _AGENTS.clear()
    for gate, agent, engine in agents:
        try:
            agent.close()
        except Exception as exc:
            logger.warning("Failed to close PD credit agent: %s", exc)
        engine.set_pd_credit_gate(None)


atexit.register(close_all)
