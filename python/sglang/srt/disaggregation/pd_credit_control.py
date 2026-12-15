"""JSON/TCP control channel for Decode-driven PD credit grant/revoke."""

from __future__ import annotations

import json
import logging
import socket
import socketserver
import threading


logger = logging.getLogger(__name__)
_MAX_FRAME_BYTES = 64 * 1024


class PdCreditProtocolError(RuntimeError):
    pass


def _send_json(stream, value):
    payload = (json.dumps(value, separators=(",", ":")) + "\n").encode("ascii")
    if len(payload) > _MAX_FRAME_BYTES:
        raise PdCreditProtocolError("credit control frame is too large")
    stream.write(payload)
    stream.flush()


def _recv_json(stream):
    line = stream.readline(_MAX_FRAME_BYTES + 1)
    if len(line) > _MAX_FRAME_BYTES:
        raise PdCreditProtocolError("credit control frame is too large")
    if not line:
        raise EOFError("credit control connection closed")
    try:
        value = json.loads(line.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PdCreditProtocolError("invalid credit control frame") from exc
    if not isinstance(value, dict):
        raise PdCreditProtocolError("credit control frame must be an object")
    return value


def _session_and_epoch(message):
    session = message.get("session")
    epoch = message.get("epoch")
    if not isinstance(session, str) or not session.strip():
        raise PdCreditProtocolError("session must be a non-empty string")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise PdCreditProtocolError("epoch must be a non-negative integer")
    return session.strip(), epoch


class PdCreditAgent(socketserver.ThreadingTCPServer):
    """Prefill-side server applying Decode commands to one PdCreditGate."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, gate, host="127.0.0.1", port=0, timeout=5.0):
        self.gate = gate
        self.timeout = timeout
        super().__init__((host, port), _CreditRequestHandler)
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    @property
    def address(self):
        return self.server_address

    def handle_credit_message(self, message):
        message_type = message.get("type")
        if message_type == "PING":
            return {"type": "PONG"}
        if message_type == "HELLO":
            return {"type": "HELLO_ACK"}
        session, epoch = _session_and_epoch(message)
        if message_type == "RESET":
            self.gate.reset(session)
            accepted = True
        elif message_type == "GRANT":
            accepted = self.gate.grant(
                session,
                epoch,
                message["credit_bytes"],
                message["valid_for_ms"] / 1000.0,
            )
        elif message_type == "REVOKE":
            accepted = self.gate.revoke(session, epoch)
        else:
            raise PdCreditProtocolError(f"unsupported message type: {message_type}")
        return {
            "type": "ACK",
            "session": session,
            "epoch": epoch,
            "accepted": accepted,
        }

    def close(self):
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=self.timeout)


class _CreditRequestHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(self.server.timeout)
        stream = self.request.makefile("rwb")
        try:
            while True:
                try:
                    message = _recv_json(stream)
                    response = self.server.handle_credit_message(message)
                except EOFError:
                    break
                except Exception as exc:
                    response = {"type": "ERROR", "error": str(exc)}
                try:
                    _send_json(stream, response)
                except (OSError, PdCreditProtocolError):
                    break
        finally:
            try:
                stream.close()
            except OSError:
                pass


class PdCreditConnection:
    """Persistent controller connection; a lost ACK is never auto-retried."""

    def __init__(self, host, port, timeout=5.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock = None
        self.stream = None

    def _ensure_connected(self):
        if self.sock is None:
            self.sock = socket.create_connection(
                (self.host, self.port), timeout=self.timeout
            )
            self.sock.settimeout(self.timeout)
            self.stream = self.sock.makefile("rwb")

    def request(self, message):
        try:
            self._ensure_connected()
            _send_json(self.stream, message)
            response = _recv_json(self.stream)
        except Exception as exc:
            self.close()
            raise PdCreditProtocolError(str(exc)) from exc
        if response.get("type") == "ERROR":
            raise PdCreditProtocolError(response.get("error", "agent error"))
        if response.get("type") == "PONG" and message["type"] == "PING":
            return True
        session, epoch = _session_and_epoch(message)
        if response.get("type") != "ACK":
            raise PdCreditProtocolError(f"unexpected response: {response}")
        if response.get("session") != session or response.get("epoch") != epoch:
            raise PdCreditProtocolError(f"mismatched ACK: {response}")
        return bool(response.get("accepted"))

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class PdCreditController:
    """Decode-side issuer of ordered GRANT/REVOKE commands per PD target."""

    def __init__(self, timeout=5.0):
        self.timeout = timeout
        self._targets = {}
        self._connections = {}
        self._lock = threading.Lock()

    def register_target(self, session, host, port, *, initial_epoch=0):
        with self._lock:
            target = self._targets.setdefault(
                session, {"targets": set(), "epoch": initial_epoch}
            )
            address = (host, port)
            target["targets"].add(address)
            connections = self._connections.setdefault(session, {})
            previous = connections.pop(address, None)
            if previous is not None:
                previous.close()
            connections[address] = PdCreditConnection(
                host, port, timeout=self.timeout
            )

    def unregister_target(self, session, host, port):
        with self._lock:
            address = (host, port)
            target = self._targets.get(session)
            if target is not None:
                target["targets"].discard(address)
            connection = self._connections.get(session, {}).pop(address, None)
            if connection is not None:
                connection.close()

    def _next_epoch(self, session):
        target = self._targets[session]
        target["epoch"] += 1
        return target["epoch"]

    def _request(self, session, message):
        with self._lock:
            results = []
            errors = []
            for address, connection in self._connections[session].items():
                try:
                    results.append(connection.request(message))
                except Exception as exc:
                    errors.append(f"{address}: {exc}")
            if errors:
                raise PdCreditProtocolError("; ".join(errors))
            return all(results)

    def reset(self, session):
        with self._lock:
            self._targets[session]["epoch"] = 0
        return self._request(
            session,
            {"type": "RESET", "session": session, "epoch": 0},
        )

    def grant(self, session, credit_bytes, valid_for_ms):
        with self._lock:
            epoch = self._next_epoch(session)
        return self._request(
            session,
            {
                "type": "GRANT",
                "session": session,
                "epoch": epoch,
                "credit_bytes": credit_bytes,
                "valid_for_ms": valid_for_ms,
            },
        )

    def revoke(self, session):
        with self._lock:
            epoch = self._next_epoch(session)
        return self._request(
            session,
            {"type": "REVOKE", "session": session, "epoch": epoch},
        )

    def ping(self, session):
        return self._request(session, {"type": "PING"})

    def close(self):
        with self._lock:
            for connections in self._connections.values():
                for connection in connections.values():
                    connection.close()
            self._connections.clear()
            self._targets.clear()
