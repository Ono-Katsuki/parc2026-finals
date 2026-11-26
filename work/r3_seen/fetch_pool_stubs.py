#!/usr/bin/env python3
"""10/29 r3pa の配合を Mac で box と同じ make_mix で作り直すための「軽い npz」を作る。
HF 上の π 産プールの npz から meta(先頭のメンバー)と action_i(末尾のメンバー)だけを Range で取り、
<out>/<pool>/<同じファイル名>.npz に meta + action_i だけを書く(画像・state・joint は入れない。make_mix の bal が読むのはこの 2 つだけ)。
usage: fetch_pool_stubs.py <repo> <tokenfile> <pool> <out dir>
"""
import io, json, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, requests
from huggingface_hub import HfApi

repo, tokf, pool, out = sys.argv[1:5]
tok = open(os.path.expanduser(tokf)).read().strip()
dst = os.path.join(out, pool); os.makedirs(dst, exist_ok=True)
items = sorted(((x.path, x.size) for x in HfApi(token=tok).list_repo_tree(repo, path_in_repo=pool, repo_type="dataset") if x.path.endswith(".npz")))
todo = [(p, s) for p, s in items if not os.path.exists(os.path.join(dst, os.path.basename(p)))]
print(f"{pool}: {len(items)} 本、残り {len(todo)}", flush=True)
S = requests.Session(); S.headers["Authorization"] = f"Bearer {tok}"
BLK = 1 << 17

class RangeFile(io.RawIOBase):
    """必要なブロックだけ HTTP Range で取る読み取り専用ファイル(zipfile に渡す)。"""
    def __init__(self, path, size):
        self.url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"; self.size = size; self.pos = 0; self.blk = {}; self.nreq = 0
    def _get(self, a, b):
        for k in range(8):
            r = S.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=60)
            if r.status_code in (200, 206):
                self.nreq += 1; return r.content
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(float(r.headers.get("Retry-After") or 5 * (k + 1))); continue
            raise RuntimeError(f"HTTP {r.status_code}")
        raise RuntimeError("retries")
    def _block(self, i):
        if i not in self.blk:
            a = i * BLK; b = min(self.size, a + BLK) - 1
            self.blk[i] = self._get(a, b)
        return self.blk[i]
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos)); out = bytearray()
        while n > 0:
            i, o = divmod(self.pos, BLK); b = self._block(i); c = b[o:o + n]
            out += c; self.pos += len(c); n -= len(c)
            if not c: break
        return bytes(out)
    def readinto(self, buf):
        d = self.read(len(buf)); buf[:len(d)] = d; return len(d)

def stub(path, size):
    rf = RangeFile(path, size)
    with zipfile.ZipFile(rf) as z:
        names = z.namelist()
        meta = np.lib.format.read_array(io.BytesIO(z.read("meta.npy")), allow_pickle=True)
        acts = {n[:-4]: np.lib.format.read_array(io.BytesIO(z.read(n))) for n in names if n.startswith("action_")}
    tmp = os.path.join(dst, "." + os.path.basename(path))
    with open(tmp, "wb") as f:
        np.savez(f, meta=meta, **acts)
    os.replace(tmp, os.path.join(dst, os.path.basename(path)))
    return rf.nreq

n_ok = n_err = nreq = 0; t0 = time.time()
with ThreadPoolExecutor(16) as ex:
    futs = {ex.submit(stub, p, s): p for p, s in todo}
    for k, fu in enumerate(as_completed(futs), 1):
        try: nreq += fu.result(); n_ok += 1
        except Exception as e:
            n_err += 1; print(f"  ★ {os.path.basename(futs[fu])}: {type(e).__name__} {str(e)[:80]}", flush=True)
        if k % 500 == 0: print(f"  {k}/{len(todo)} {time.time() - t0:.0f}s 要求 {nreq}", flush=True)
print(f"{pool}: 作成 {n_ok}・失敗 {n_err}・要求 {nreq}・{time.time() - t0:.0f}s → {dst}", flush=True)
