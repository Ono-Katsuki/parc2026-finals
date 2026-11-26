#!/usr/bin/env python3
"""10/29 r3pa の配合を Mac で再現するため、HF 上の π 産プールの npz から meta だけを Range で取る(全体 22.6GB は Mac に入らない)。
collect_dpo は np.savez_compressed(meta=..., ...) で meta を最初のメンバーに書くので、先頭の数十 KB に meta.npy がある。
出力: <out>/<pool>.jsonl(1 行 = {"file": 名前, "meta": {...}})。済みのファイルは飛ばす(再実行で続きから)。
usage: fetch_pool_metas.py <repo> <tokenfile> <pool> <out dir>
"""
import json, os, struct, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, requests
from huggingface_hub import HfApi

repo, tokf, pool, out = sys.argv[1:5]
tok = open(os.path.expanduser(tokf)).read().strip()
os.makedirs(out, exist_ok=True)
dst = os.path.join(out, pool + ".jsonl")
done = set()
if os.path.exists(dst):
    for ln in open(dst):
        try: done.add(json.loads(ln)["file"])
        except Exception: pass
files = sorted(x.path for x in HfApi(token=tok).list_repo_tree(repo, path_in_repo=pool, repo_type="dataset") if x.path.endswith(".npz"))
todo = [f for f in files if os.path.basename(f) not in done][:int(os.environ.get("LIMIT", 10**9))]
print(f"{pool}: {len(files)} 本、済み {len(done)}、残り {len(todo)}", flush=True)
S = requests.Session(); S.headers["Authorization"] = f"Bearer {tok}"

def get(path, a, b):
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    for k in range(8):
        r = S.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=60)
        if r.status_code in (200, 206):
            return r.content
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After") or 5 * (k + 1))); continue
        raise RuntimeError(f"HTTP {r.status_code}")
    raise RuntimeError("retries")

def meta_of(path):
    buf = get(path, 0, 65535)
    sig, ver, flag, comp, _t, _d, crc, csz, usz, nl, xl = struct.unpack("<IHHHHHIIIHH", buf[:30])
    assert sig == 0x04034B50, "local header でない"
    name = buf[30:30 + nl].decode()
    assert name == "meta.npy", f"先頭が {name}"
    extra = buf[30 + nl:30 + nl + xl]
    if csz == 0xFFFFFFFF or usz == 0xFFFFFFFF:   # zip64(numpy は force_zip64)
        i = 0
        while i + 4 <= len(extra):
            hid, hl = struct.unpack("<HH", extra[i:i + 4])
            if hid == 1:
                vals = struct.unpack("<" + "Q" * (hl // 8), extra[i + 4:i + 4 + hl]); usz, csz = vals[0], vals[1]; break
            i += 4 + hl
    a = 30 + nl + xl
    if a + csz > len(buf):
        buf = buf + get(path, len(buf), a + csz - 1)
    raw = buf[a:a + csz]
    data = zlib.decompress(raw, -15) if comp == 8 else raw
    import io
    arr = np.lib.format.read_array(io.BytesIO(data), allow_pickle=True)
    return json.loads(str(arr))

n_ok = n_err = 0; t0 = time.time()
with open(dst, "a") as fo, ThreadPoolExecutor(16) as ex:
    futs = {ex.submit(meta_of, p): p for p in todo}
    for k, fu in enumerate(as_completed(futs), 1):
        p = futs[fu]
        try:
            fo.write(json.dumps({"file": os.path.basename(p), "meta": fu.result()}) + "\n"); n_ok += 1
        except Exception as e:
            n_err += 1; print(f"  ★ {os.path.basename(p)}: {type(e).__name__} {str(e)[:80]}", flush=True)
        if k % 500 == 0:
            fo.flush(); print(f"  {k}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
print(f"{pool}: 取得 {n_ok}・失敗 {n_err}・{time.time() - t0:.0f}s → {dst}", flush=True)
