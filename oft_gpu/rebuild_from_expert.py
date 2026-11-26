#!/usr/bin/env python3
"""★ 11/02 export_expert.py で残した expert の部分から、元の ckpt と同じ重み(model.safetensors)を作り直す(Mac 用)。
  --base は expert 以外が同じ(MANIFEST の digest_nonexpert が一致する)ckpt の model.safetensors を持つ dir。
  例: HF HF_MODELS_USER の pi/r3/r3t2m/ckpt_100000(素の π + r3t2m の expert)。expert 以外の一致を確かめてから差し替え、
  最後に全テンソルの digest が MANIFEST の digest_all と一致することを確かめる(一致しなければ消して止める)。
  メモリ: base を全部読む(約 9GB)。Mac(24GB)では π のサーバや sim と同時に動かさない。
usage: python rebuild_from_expert.py --base <dir> --expert <dir> --out <policy dir>
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_expert import EXPERT, digest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--expert", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, exd, out = Path(a.base), Path(a.expert), Path(a.out)
    man = json.loads((exd / "MANIFEST.json").read_text())
    if tuple(man["expert_prefixes"]) != EXPERT:
        sys.exit("★ 面の名前が export のときと違う")
    with safe_open(str(base / "model.safetensors"), "pt") as f:
        keys = list(f.keys())
        nx = [k for k in keys if not k.startswith(EXPERT)]
        d_nx = digest(f, nx)
    if d_nx != man["digest_nonexpert"]:
        sys.exit(f"★ base の expert 以外が違う({d_nx[:12]} ≠ {man['digest_nonexpert'][:12]})→ 別の base を使う")
    sd = load_file(str(base / "model.safetensors"))
    sub = load_file(str(exd / "expert.safetensors"))
    if sorted(sub) != sorted(k for k in keys if k.startswith(EXPERT)):
        sys.exit("★ expert の名前の集合が base と違う")
    sd.update(sub)
    out.mkdir(parents=True, exist_ok=True)
    mp = out / "model.safetensors"
    save_file(sd, str(mp), metadata=man.get("metadata") or None)
    del sd, sub
    for name in man["small_files"]:
        shutil.copy2(exd / name, out / name)
    with safe_open(str(mp), "pt") as f:
        d_all = digest(f, list(f.keys()))
    if d_all != man["digest_all"]:
        mp.unlink()
        sys.exit(f"★ 作り直した重みが元と違う({d_all[:12]} ≠ {man['digest_all'][:12]})→ 消した")
    print(f"{out}: 元の {man['ckpt']} と全テンソルが一致(digest {d_all[:12]})")


if __name__ == "__main__":
    main()
