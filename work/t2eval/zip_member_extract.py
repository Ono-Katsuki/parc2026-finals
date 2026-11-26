#!/usr/bin/env python3
"""★ 11/02 夜 HF 上の提出 zip(9.1GB)から、中の model_weights/policy/ だけを HTTP の範囲指定で直接取り出す(zip を Mac のディスクに置かない)。
  Mac の空きが 11GB(スワップ 10GB)で、zip + 展開(18GB)が入らないため。zipfile に範囲指定で読むファイルを渡し、各ファイルの CRC は zipfile が確かめる。
  取り出した後、expert 以外の digest が期待値(既定 ff388e72 = 80k・r3t2m4 共通)と一致するかを確かめる。
usage: python zip_member_extract.py <リポ内の zip のパス> <出力 dir> [--prefix model_weights/policy/] [--nonexpert ff388e72...]
"""
import argparse
import io
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url

REPO = "HF_MODELS_USER/parc2026-models"


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, token):
        self.s = requests.Session()
        r = self.s.get(url, headers={"Authorization": f"Bearer {token}", "Range": "bytes=0-0"}, allow_redirects=False, timeout=60)
        self.url = r.headers["Location"] if r.status_code in (301, 302, 303, 307, 308) else url
        self.auth = {} if self.url != url else {"Authorization": f"Bearer {token}"}
        r = self.s.get(self.url, headers={**self.auth, "Range": "bytes=0-0"}, timeout=60)
        assert r.status_code == 206, (r.status_code, r.text[:200])
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        for i in range(5):
            try:
                r = self.s.get(self.url, headers={**self.auth, "Range": f"bytes={self.pos}-{end}"}, timeout=120)
                if r.status_code == 206:
                    break
            except requests.RequestException:
                pass
            time.sleep(2 * (i + 1))
        else:
            raise IOError(f"範囲 {self.pos}-{end} を取れない")
        n = len(r.content)
        b[:n] = r.content
        self.pos += n
        return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path"); ap.add_argument("out")
    ap.add_argument("--prefix", default="model_weights/policy/")
    ap.add_argument("--nonexpert", default="ff388e7281e4dcd0eece6db7c44b38c4f9334507bd43378f043dedaef1917c49")
    a = ap.parse_args()
    tok = Path("~/.hf_token_models").expanduser().read_text().strip()
    raw = HttpRangeFile(hf_hub_url(REPO, a.path, repo_type="dataset"), tok)
    z = zipfile.ZipFile(io.BufferedReader(raw, buffer_size=32 << 20))
    names = [n for n in z.namelist() if not n.endswith("/") and (a.prefix in n)]
    pre = next(n for n in names if n.endswith(a.prefix + "model.safetensors"))[: -len("model.safetensors")]
    names = [n for n in names if n.startswith(pre)]
    out = Path(a.out); tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    t0 = time.time()
    for n in names:
        dst = tmp / n[len(pre):]
        dst.parent.mkdir(parents=True, exist_ok=True)
        with z.open(n) as s, open(dst, "wb") as d:   # 読み終わりで CRC を確かめる(違えば BadZipFile)
            shutil.copyfileobj(s, d, 64 << 20)
        print(f"  {n[len(pre):]} {dst.stat().st_size / 1e9:.2f}GB({time.time() - t0:.0f} 秒)", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "oft_gpu"))
    from export_expert import EXPERT, digest
    from safetensors import safe_open
    with safe_open(str(tmp / "model.safetensors"), "pt") as f:
        d_nx = digest(f, [k for k in f.keys() if not k.startswith(EXPERT)])
    if a.nonexpert and d_nx != a.nonexpert:
        sys.exit(f"★ expert 以外の digest が違う({d_nx[:12]} ≠ {a.nonexpert[:12]})→ 使わない({tmp} に残す)")
    shutil.rmtree(out, ignore_errors=True); os.rename(tmp, out)
    (out / "CURRENT").write_text(f"zip:{a.path}\n")
    print(f"{out}: {a.path} の {pre} を取り出した(expert 以外 {d_nx[:12]} 一致)")


if __name__ == "__main__":
    main()
