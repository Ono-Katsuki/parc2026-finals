#!/usr/bin/env python3
"""Receive a remote zip as sequential byte chunks (POSTed by the Playwright process) and extract it on the fly.

The zip itself never touches the disk: only the extracted members do. The central directory (posted first to
/cd?tag=T as JSON) is authoritative: each member is located by its local-header offset, inflated, and its CRC32 and
size are checked against the central directory. Listens on 127.0.0.1 only. Single-threaded, so chunks are applied
in the order they arrive; a chunk is accepted only at the exact next expected offset (re-posting the same chunk is a
no-op), so a client retry cannot corrupt the output.

usage: python3 -I zip_recv.py <port> <log> <tag>=<dest_dir> [<tag>=<dest_dir> ...]
"""
import hashlib
import json
import os
import struct
import sys
import time
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

PORT, LOG = int(sys.argv[1]), sys.argv[2]
DEST = dict(a.split("=", 1) for a in sys.argv[3:])
BIG = 10 << 20  # sha256 for members larger than this


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%m/%d %H:%M:%S')} {msg}\n")


def safe_path(root, name):
    if name.startswith("/") or "\\" in name or any(p in ("..",) for p in name.split("/")):
        raise ValueError(f"unsafe member name: {name!r}")
    p = os.path.normpath(os.path.join(root, name))
    if not (p == root or p.startswith(root + os.sep)):
        raise ValueError(f"escapes dest: {name!r}")
    return p


class Stream:
    def __init__(self, tag, ents):
        self.tag, self.root = tag, os.path.realpath(DEST[tag])
        if os.path.exists(self.root) and os.listdir(self.root):
            raise RuntimeError(f"dest not empty: {self.root}")
        os.makedirs(self.root, exist_ok=True)
        self.ents = sorted(ents, key=lambda e: e["lho"])
        self.pos = self.ents[0]["lho"]          # absolute zip offset of buf[k]
        self.buf = bytearray()
        self.k = 0                               # read index into buf (compacted once per feed)
        self.i = 0                               # current member index
        self.state = "header"
        self.out = None
        self.done_names = []
        self.manifest = []
        self.total_u = 0
        log(f"[{tag}] cd: {len(self.ents)} members, first lho {self.pos}, dest {self.root}")

    def avail(self):
        return len(self.buf) - self.k

    def expected(self):
        return self.pos + self.avail()

    def feed(self, off, data):
        if off + len(data) <= self.expected():
            return "dup"
        if off != self.expected():
            raise RuntimeError(f"gap: got {off}, expected {self.expected()}")
        if self.k:
            del self.buf[:self.k]
            self.k = 0
        self.buf += data
        self._run()
        return "ok"

    def _consume(self, n):
        self.k += n
        self.pos += n

    def _run(self):
        while self.i < len(self.ents):
            e = self.ents[self.i]
            if self.state == "skip":                       # skip to this member's local header
                need = e["lho"] - self.pos
                if need < 0:
                    raise RuntimeError(f"overlap before {e['name']}")
                take = min(need, self.avail())
                self._consume(take)
                if self.pos < e["lho"]:
                    return
                self.state = "header"
            if self.state == "header":
                if self.avail() < 30:
                    return
                sig, _, flag, method, _, _, _, _, _, nl, xl = struct.unpack("<IHHHHHIIIHH", bytes(self.buf[self.k:self.k + 30]))
                if sig != 0x04034B50:
                    raise RuntimeError(f"bad local header for {e['name']} at {self.pos}")
                if self.avail() < 30 + nl + xl:
                    return
                lname = bytes(self.buf[self.k + 30:self.k + 30 + nl]).decode("utf-8", "replace")
                if lname != e["name"] or method != e["method"]:
                    raise RuntimeError(f"local/cd mismatch: {lname!r} vs {e['name']!r}")
                self._consume(30 + nl + xl)
                path = safe_path(self.root, e["name"])
                if e["name"].endswith("/"):
                    os.makedirs(path, exist_ok=True)
                    self.out = None
                else:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    if method not in (0, 8):
                        raise RuntimeError(f"unsupported method {method} for {e['name']}")
                    self.out = open(path, "wb")
                self.left = e["csize"]
                self.crc, self.usz = 0, 0
                self.sha = hashlib.sha256() if e["usize"] > BIG else None
                self.dec = zlib.decompressobj(-15) if method == 8 else None
                self.state = "data"
            if self.state == "data":
                take = min(self.left, self.avail())
                if take:
                    chunk = bytes(self.buf[self.k:self.k + take])
                    self._consume(take)
                    self.left -= take
                    out = self.dec.decompress(chunk) if self.dec else chunk
                    self._write(out)
                if self.left:
                    return
                if self.dec:
                    self._write(self.dec.flush())
                if self.out:
                    self.out.close()
                if f"{self.crc & 0xFFFFFFFF:08x}" != e["crc"] or self.usz != e["usize"]:
                    raise RuntimeError(f"CRC/size mismatch {e['name']}: {self.crc & 0xFFFFFFFF:08x}/{self.usz} vs {e['crc']}/{e['usize']}")
                self.total_u += self.usz
                self.manifest.append({"name": e["name"], "usize": self.usz, "crc32": e["crc"],
                                      **({"sha256": self.sha.hexdigest()} if self.sha else {})})
                if e["usize"] > BIG:
                    log(f"[{self.tag}] ok {e['name']} {self.usz} B crc {e['crc']}")
                self.i += 1
                self.state = "skip"
        if self.i == len(self.ents) and not getattr(self, "finished", False):
            self.finished = True
            with open(os.path.join(self.root, "..", f"MANIFEST_{self.tag}.json"), "w") as f:
                json.dump({"tag": self.tag, "members": len(self.manifest), "total_usize": self.total_u,
                           "files": self.manifest}, f, ensure_ascii=False, indent=1)
            log(f"[{self.tag}] DONE {len(self.manifest)} members, {self.total_u} B, all CRC ok")

    def _write(self, out):
        if not out:
            return
        self.crc = zlib.crc32(out, self.crc)
        self.usz += len(out)
        if self.sha:
            self.sha.update(out)
        if self.out:
            self.out.write(out)


STREAMS = {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        st = {t: {"expected": s.expected(), "member": s.i, "of": len(s.ents), "done": getattr(s, "finished", False)}
              for t, s in STREAMS.items()}
        self._reply(200, st)

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        n = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(n)
        try:
            tag = q["tag"]
            if tag not in DEST:
                raise KeyError(f"unknown tag {tag}")
            if u.path == "/cd":
                if tag in STREAMS:
                    return self._reply(200, {"status": "cd already set", "expected": STREAMS[tag].expected()})
                STREAMS[tag] = Stream(tag, json.loads(data))
                return self._reply(200, {"status": "ok", "expected": STREAMS[tag].expected()})
            if u.path == "/put":
                s = STREAMS[tag]
                r = s.feed(int(q["off"]), data)
                return self._reply(200, {"status": r, "expected": s.expected(), "done": getattr(s, "finished", False)})
            self._reply(404, {"err": "path"})
        except Exception as ex:  # noqa: BLE001
            log(f"ERROR {type(ex).__name__}: {ex}")
            self._reply(500, {"err": f"{type(ex).__name__}: {ex}"})


if __name__ == "__main__":
    log(f"listen 127.0.0.1:{PORT} dests {DEST}")
    HTTPServer(("127.0.0.1", PORT), H).serve_forever()
