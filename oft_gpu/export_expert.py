#!/usr/bin/env python3
"""★ 11/02 R3 の最後の box セッション: ckpt から学習した面(expert)だけを抜き出して残す。記録 records/2026-10-30/r3x.md「11/02 最後の箱」。
  box の枠(コース全体 120h)が尽きると起動も取り出しもできない。ckpt は 1 本 9〜10.5GB で HF(HF_MODELS_USER、空き約 28GB)に数本しか置けない。
  学習は --surface expert だけ(work/train_sft_pi05_fast.py の SURFACES["expert"])なので、それ以外の引数は素の π と同じ
  → expert の部分(途中の ckpt は BF16 で約 0.7GB)と小さい設定ファイルだけを残せば、Mac で同じ重みに戻せる(oft_gpu/rebuild_from_expert.py)。
  MANIFEST.json に「全テンソルの digest」「expert 以外の digest」「expert の digest」を書く。戻した後に全テンソルの digest が一致すれば同じ重み。
  expert 以外の digest は、どの run の ckpt でも同じはず(素の π)→ 違ったら抜き出しだけでは戻せない(★ を出す)。
usage: ~/venv_pi/bin/python export_expert.py <ckpt dir> <out dir> [--ref-nonexpert <digest>]
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXPERT = ("model.action_in_proj", "model.action_out_proj", "model.time_mlp_in", "model.time_mlp_out",
          "model.paligemma_with_expert.gemma_expert")   # = train_sft_pi05_fast.py の SURFACES["expert"]


def tensor_bytes(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.uint8).numpy().tobytes() if t.numel() else b""


def digest(f, keys) -> str:
    h = hashlib.sha256()
    for k in sorted(keys):
        t = f.get_tensor(k)
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(tensor_bytes(t))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("out")
    ap.add_argument("--ref-nonexpert", default="", help="expert 以外の digest の期待値(違えば止める)")
    a = ap.parse_args()
    ck, out = Path(a.ckpt), Path(a.out)
    mp = ck / "model.safetensors"
    if not mp.is_file():
        sys.exit(f"★ {mp} が無い")
    out.mkdir(parents=True, exist_ok=True)
    with safe_open(str(mp), "pt") as f:
        keys = list(f.keys()); meta = f.metadata() or {}
        ex = [k for k in keys if k.startswith(EXPERT)]; nx = [k for k in keys if not k.startswith(EXPERT)]
        if not ex or not nx:
            sys.exit(f"★ expert {len(ex)} 個・それ以外 {len(nx)} 個 → 面の名前が合っていない")
        d_all, d_ex, d_nx = digest(f, keys), digest(f, ex), digest(f, nx)
        if a.ref_nonexpert and d_nx != a.ref_nonexpert:
            sys.exit(f"★ expert 以外が期待値と違う({d_nx[:12]} ≠ {a.ref_nonexpert[:12]})→ 抜き出しだけでは戻せない")
        sub = {k: f.get_tensor(k) for k in ex}
    n_par = sum(t.numel() for t in sub.values())
    tmp = out / "expert.safetensors.tmp"
    save_file(sub, str(tmp), metadata=meta); tmp.replace(out / "expert.safetensors")
    small = []
    for p in sorted(ck.iterdir()):
        if p.is_file() and p.name != "model.safetensors" and p.suffix in (".json", ".safetensors"):
            shutil.copy2(p, out / p.name); small.append(p.name)
    h = hashlib.sha256()
    with open(mp, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    man = {"ckpt": str(ck), "model_safetensors_sha256": h.hexdigest(), "model_safetensors_bytes": mp.stat().st_size,
           "n_tensors": len(keys), "n_expert": len(ex), "expert_params": n_par,
           "expert_dtypes": sorted({str(t.dtype) for t in sub.values()}),
           "digest_all": d_all, "digest_expert": d_ex, "digest_nonexpert": d_nx, "metadata": meta,
           "expert_prefixes": list(EXPERT), "small_files": small,
           "rebuild": "oft_gpu/rebuild_from_expert.py --base <expert 以外の digest が同じ ckpt> --expert <この dir> --out <policy dir>"}
    (out / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"{ck} → {out}: expert {len(ex)} 個 {n_par / 1e6:.0f}M {man['expert_dtypes']} "
          f"{(out / 'expert.safetensors').stat().st_size / 1e9:.2f}GB / 全 {len(keys)} 個・"
          f"digest 全 {d_all[:12]} expert以外 {d_nx[:12]}")


if __name__ == "__main__":
    main()
