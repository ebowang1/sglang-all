"""Single-client local PD Router. Never proxy management endpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import time

import pd_config as c
from pd_preflight import backend_identity
from pd_workload import RANKS, require, events, encoded


def split_request(body, batch):
    require(body["pd_batch"] == batch, "wrong batch")
    rank, rid = body["routed_dp_rank"], body["rid"]
    require(type(rank) is int and rank in RANKS and isinstance(rid, str) and
            rid.startswith(batch+"-"), "invalid route")
    room = secrets.randbits(60)*4 + rank
    common = dict(rid=rid, input_ids=body["input_ids"], sampling_params=body["sampling_params"],
                  routed_dp_rank=rank, bootstrap_room=room,
                  bootstrap_host=c.HEAD["prefill"], bootstrap_port=c.BOOT)
    return dict(common, stream=False), dict(common, stream=True, disagg_prefill_dp_rank=rank)


def post_p(p):
    meta = c.get(c.API["prefill"]+"/generate", p, 620)["meta_info"]
    require(meta["id"] == p["rid"] and meta["dp_rank"] == p["routed_dp_rank"],
            "Prefill request identity mismatch")
    require(meta["finish_reason"]["type"] in ("length", "stop"), "Prefill failed")
    return {k: meta[k] for k in ("id", "dp_rank", "prompt_tokens", "cached_tokens",
                                 "cached_tokens_details", "finish_reason", "pd_timing") if k in meta}


class Router(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/health":
            return self.send_error(404)
        data = encoded(dict(batch=self.server.batch, api=c.API, config=c.CONFIG_ID,
                            scripts=c.SCRIPT_ID))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/generate":
            return self.send_error(404)
        try:
            size = int(self.headers["Content-Length"])
            require(0 < size <= 8*1024*1024, "invalid request size")
            p, d = split_request(json.loads(self.rfile.read(size)), self.server.batch)
        except Exception as exc:
            return self.send_error(400, str(exc))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            # P supplies the transfer completion and routing receipt. Don't
            # hold back the first D token while waiting for that receipt.
            with ThreadPoolExecutor(1) as executor:
                receipt = executor.submit(post_p, p)
                with c.request(c.API["decode"]+"/generate", d, 620) as response:
                    for _, data in events(response, time.perf_counter()+620):
                        if data == b"[DONE]":
                            break
                        self.wfile.write(b"data: "+data+b"\n\n")
                    else:
                        raise ValueError("incomplete Decode stream")
                route = dict(room=p["bootstrap_room"], prefill=receipt.result())
                self.wfile.write(b"data: "+encoded({"pd_receipt": route})+b"\n\ndata: [DONE]\n\n")
                print(json.dumps({"id": p["rid"], "room": route["room"],
                                  "p_dp": p["routed_dp_rank"], "d_dp": d["routed_dp_rank"]}),
                      flush=True)
        except Exception as exc:
            self.wfile.write(b"data: "+encoded({"error": str(exc)})+b"\n\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", required=True)
    batch = c.batch_id(parser.parse_args().serve)
    backend_identity(batch)
    with ThreadingHTTPServer(("127.0.0.1", c.ROUTER_PORT), Router) as server:
        server.batch = batch
        server.serve_forever()
