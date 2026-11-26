#!/usr/bin/env python3
"""学習後のチェックポイントが、ベースからどれだけ動いたかを層ごとに出す。

    python work/verify_sft_delta.py work/sft_runs/<タグ>/checkpoint

## なぜ要るか
**loss が下がることは重みが動いた証拠にならない。**学習対象の一部だけが動いていても
loss は下がる。OFT で 7 連敗したときは、fp32 の層だけが動き bf16 の層が凍っていたのに
loss は正常に見えていた（[[parc2026-bf16-froze-training]]）。

π₀.₅ の `gemma_expert` は bf16 で入っているので、fp32 に上げ忘れると同じことが起きる。
**上げたつもりが効いているか**は、重みの差分でしか確かめられない。

対照として、学習対象**外**の層（vision tower）も出す。ここが動いていたら別の異常。
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

R = Path(__file__).resolve().parent.parent
BASE = Path(R / "work/mps_pi05/model_weights/policy")

GROUPS = {
    "action_in_proj":  "model.action_in_proj",
    "action_out_proj": "model.action_out_proj",
    "time_mlp":        "model.time_mlp",
    "gemma_expert":    "model.paligemma_with_expert.gemma_expert",
    "★対照 vision":    "model.paligemma_with_expert.paligemma.model.vision_tower",
}


def files(d: Path) -> list[Path]:
    fs = sorted(d.glob("*.safetensors"))
    if not fs:
        raise SystemExit(f"★ safetensors が無い: {d}")
    return fs


def index(d: Path) -> dict[str, Path]:
    out = {}
    for f in files(d):
        with safe_open(f, framework="pt", device="cpu") as h:
            for k in h.keys():
                out[k] = f
    return out


def main() -> int:
    ck = Path(sys.argv[1])
    base = Path(sys.argv[2]) if len(sys.argv) > 2 else BASE
    ib, ic = index(base), index(ck)

    stat = defaultdict(lambda: {"n": 0, "chg": 0, "max": 0.0, "dtype": set(), "layers": 0})
    for k, f in ic.items():
        g = next((g for g, pre in GROUPS.items() if k.startswith(pre)), None)
        if g is None or k not in ib:
            continue
        with safe_open(f, framework="pt", device="cpu") as h:
            a = h.get_tensor(k)
        with safe_open(ib[k], framework="pt", device="cpu") as h:
            b = h.get_tensor(k)
        if a.shape != b.shape:
            continue
        d = (a.float() - b.float()).abs()
        s = stat[g]
        s["n"] += d.numel(); s["chg"] += int((d > 0).sum())
        s["max"] = max(s["max"], float(d.max())); s["layers"] += 1
        s["dtype"].add(str(a.dtype))

    print(f"{'層':16} {'パラメータ':>12} {'動いた割合':>10} {'max|diff|':>12}  dtype")
    for g in GROUPS:
        s = stat.get(g)
        if not s or not s["n"]:
            print(f"{g:16} {'—':>12}"); continue
        print(f"{g:16} {s['n']:12,} {100*s['chg']/s['n']:9.1f}% {s['max']:12.3g}  "
              f"{','.join(sorted(s['dtype']))}")

    ex = stat.get("gemma_expert")
    if ex and ex["n"]:
        r = 100 * ex["chg"] / ex["n"]
        print()
        if r < 50:
            print(f"★ gemma_expert が {r:.1f}% しか動いていない。fp32 への引き上げが効いていない疑い")
        else:
            print(f"gemma_expert は {r:.1f}% が変化。学習は効いている")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
