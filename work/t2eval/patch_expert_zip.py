#!/usr/bin/env python3
"""★ 11/05 Mac のディスクが足りないので、提出 zip の中の model.safetensors(無圧縮)の expert だけをその場で書き換える(展開も zip の作り直しもしない)。
  照合は patch_expert_inplace.py と同じ(MANIFEST の digest_nonexpert、書き換え後に expert を 1 本ずつ)。small_files が zip と違えば止める。最後に CRC を書き直す。
usage: python patch_expert_zip.py <zip(書き換える)> <expert dir>"""
import json, mmap, struct, sys, zipfile, zlib
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "oft_gpu"))
from export_expert import EXPERT, digest  # noqa: E402

DT = {"BF16": (torch.bfloat16, 2), "F32": (torch.float32, 4), "F16": (torch.float16, 2), "I64": (torch.int64, 8), "F64": (torch.float64, 8), "BOOL": (torch.bool, 1), "I32": (torch.int32, 4)}
M = "model_weights/policy/"


class InZip:
    def __init__(self, buf, off):
        n = struct.unpack("<Q", buf[off:off + 8])[0]; self.hdr = json.loads(buf[off + 8:off + 8 + n]); self.hdr.pop("__metadata__", None); self.base = off + 8 + n; self.buf = buf
    def keys(self): return list(self.hdr)
    def get_tensor(self, k):
        h = self.hdr[k]; b, e = h["data_offsets"]; dt = DT[h["dtype"]][0]
        return torch.frombuffer(bytearray(self.buf[self.base + b:self.base + e]), dtype=dt).reshape(h["shape"]) if e > b else torch.empty(h["shape"], dtype=dt)


def main():
    zp, exd = Path(sys.argv[1]), Path(sys.argv[2]); man = json.loads((exd / "MANIFEST.json").read_text())
    if tuple(man["expert_prefixes"]) != EXPERT: sys.exit("★ 面の名前が違う")
    z = zipfile.ZipFile(zp); info = z.getinfo(M + "model.safetensors")
    if info.compress_type != 0: sys.exit("★ model.safetensors が圧縮されている")
    diff = [s for s in man["small_files"] if (M + s) not in z.namelist() or z.read(M + s) != (exd / s).read_bytes()]
    if diff: sys.exit(f"★ 小さいファイルが zip と違う: {diff}")
    sd, sc = z.start_dir, len(z.infolist()); hoff = info.header_offset; z.close()
    fh = open(zp, "r+b"); buf = mmap.mmap(fh.fileno(), 0)
    nl, el = struct.unpack("<HH", buf[hoff + 26:hoff + 30]); off = hoff + 30 + nl + el
    f = InZip(buf, off); keys = f.keys(); nx = [k for k in keys if not k.startswith(EXPERT)]
    if digest(f, nx) != man["digest_nonexpert"]: sys.exit("★ 土台の expert 以外が違う → 書き換えない")
    with safe_open(str(exd / "expert.safetensors"), "pt") as g:
        ek = list(g.keys())
        if sorted(ek) != sorted(k for k in keys if k.startswith(EXPERT)): sys.exit("★ expert の名前が違う")
        for k in ek:
            if list(f.hdr[k]["shape"]) != list(g.get_slice(k).get_shape()): sys.exit(f"★ {k} の形が違う")
        n_cast = 0
        for k in ek:
            t = g.get_tensor(k); dt = DT[f.hdr[k]["dtype"]][0]; n_cast += t.dtype != dt; t = t.to(dt)
            b, e = f.hdr[k]["data_offsets"]
            raw = t.contiguous().view(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
            if len(raw) != e - b: sys.exit(f"★ {k} の大きさが違う")
            buf[f.base + b:f.base + e] = raw
        for k in ek:
            a, b2 = f.get_tensor(k), g.get_tensor(k)
            if not torch.equal(a, b2.to(a.dtype)): sys.exit(f"★ {k} が書き換え後に違う")
    if digest(f, nx) != man["digest_nonexpert"]: sys.exit("★ expert 以外が変わった")
    crc = 0; pos = off; end = off + info.file_size
    while pos < end:
        q = min(pos + (64 << 20), end); crc = zlib.crc32(buf[pos:q], crc); pos = q
    buf[hoff + 14:hoff + 18] = struct.pack("<I", crc)
    p = sd; done = False
    for _ in range(sc):
        n, x, c = struct.unpack("<HHH", buf[p + 28:p + 34])
        if buf[p + 46:p + 46 + n].decode() == info.filename: buf[p + 16:p + 20] = struct.pack("<I", crc); done = True; break
        p += 46 + n + x + c
    if not done: sys.exit("★ 中央ディレクトリに見つからない")
    buf.flush(); buf.close(); fh.close()
    print(f"{zp.name}: {man['ckpt']} を差し込み・expert {len(ek)} 個が値で一致(型を合わせた {n_cast})・expert 以外の digest 一致・CRC {crc:08x}")


if __name__ == "__main__":
    main()
