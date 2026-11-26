#!/usr/bin/env python3
"""2 つのマージ済み OFT モデルの重み平均(soup)を作る。

実測済みの原則(parc2026-weight-soup-works):
  - 2 ランの平均は単独ランを上回る。3 つ以上は混ぜない。
  - 平均対象: safetensors 全シャード + action_head / proprio_projector の .pt。
  - 付帯ファイル(config, remote code, dataset_statistics, tokenizer 類)は A 側から複製。
  - 平均後に A と差分が 0 でないことを検証(壊れた読み込みは差 0 で現れる)。
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def avg_tree(a, b):
    if torch.is_tensor(a):
        return ((a.float() + b.float()) / 2).to(a.dtype)
    if isinstance(a, dict):
        return {k: avg_tree(v, b[k]) for k, v in a.items()}
    if isinstance(a, (list, tuple)):
        return type(a)(avg_tree(x, y) for x, y in zip(a, b))
    return a  # 数値・文字列などは A 側


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, B, out = Path(a.a), Path(a.b), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    shards = sorted(p.name for p in A.glob("*.safetensors"))
    if not shards or shards != sorted(p.name for p in B.glob("*.safetensors")):
        print(f"★ 中断: シャード構成が不一致 A={shards} B={sorted(p.name for p in B.glob('*.safetensors'))}")
        return 1
    max_diff = 0.0
    for s in shards:
        wa, wb = load_file(A / s), load_file(B / s)
        if set(wa) != set(wb):
            print(f"★ 中断: {s} のキー集合が不一致")
            return 1
        m = {}
        for k in wa:
            m[k] = ((wa[k].float() + wb[k].float()) / 2).to(wa[k].dtype)
            d = (m[k].float() - wa[k].float()).abs().max().item()
            max_diff = max(max_diff, d)
        save_file(m, str(out / s))
        print(f"  {s}: {len(m)} tensors")
    if max_diff == 0.0:
        print("★ 中断: 平均が A と完全一致 = B が同一物か読み込み失敗")
        return 1
    print(f"  A との最大差 {max_diff:.3e} (非ゼロ確認)")

    for pt in ("action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt"):
        ta = torch.load(A / pt, map_location="cpu", weights_only=False)
        tb = torch.load(B / pt, map_location="cpu", weights_only=False)
        torch.save(avg_tree(ta, tb), out / pt)
        print(f"  {pt}: 平均")

    for p in A.iterdir():
        if p.suffix in (".safetensors",) or p.name.endswith("_checkpoint.pt"):
            continue
        if p.is_file():
            shutil.copy2(p, out / p.name)
    # _name_or_path スクラブ(F14)
    cfgp = out / "config.json"
    if cfgp.exists():
        cfg = json.loads(cfgp.read_text())
        v = str(cfg.get("_name_or_path", ""))
        if v.startswith("/") or "\\" in v:
            cfg["_name_or_path"] = "openvla-oft"
            cfgp.write_text(json.dumps(cfg, indent=2))
            print("  _name_or_path をスクラブ")
    print(f"soup 完了 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
