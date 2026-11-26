#!/usr/bin/env python3
"""bal 配合(data_bal/)の「1 エポック」を micro-step 数に換算する。

    python oft_gpu/bal_epoch.py --data work/data_bal --batch 1 [--json out.json]

学習器(oft/train_oft_sft.py)は GROUPS.json {group: stride} を見て、各グループの
SELECT.json {file: {episode_idx: 多重度}} のエピソードを **多重度ぶん複製**し、
各エピソードから **チャンク境界 t = 0, stride, 2·stride, …** のフレームだけを
サンプルにする(convert_data.iter_samples)。したがって

    samples = Σ_group Σ_episode 多重度 × ceil(steps / stride)
    STEPS(micro-batch 数) = ceil(samples / batch)         ← --steps に渡す値
    optimizer 更新回数    = STEPS / accum

steps は npz meta の episodes[i].steps(= action_i の長さ。pool_pi05 / pool_lp /
pool_rp で一致を確認済み)。JPEG は読まないので数秒で終わる。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="make_mix.py --leg bal の --out")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--sec-per-step", type=float, default=0.528,
                    help="所要見積り用(RTX PRO 6000 実測 0.528 秒/micro-step)")
    ap.add_argument("--json", default="", help="結果を JSON で書く先")
    a = ap.parse_args()
    root = Path(a.data)
    gp = root / "GROUPS.json"
    if not gp.is_file():
        print(f"★ GROUPS.json が無い: {root}", file=sys.stderr)
        return 1
    groups = json.load(open(gp))
    tot_samples = tot_eps_u = tot_eps_w = 0
    per_group = {}
    for g, stride in groups.items():
        sel_p = root / g / "SELECT.json"
        if not sel_p.is_file():
            print(f"  (グループ {g}: SELECT.json 無し → 0)", flush=True)
            continue
        sel = json.load(open(sel_p))
        stride = int(stride)
        n_s = n_u = n_w = 0
        missing = 0
        for fname, eps in sel.items():
            f = root / g / fname
            if not f.exists():
                missing += 1
                continue
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
            for idx, mult in eps.items():
                e = m["episodes"][int(idx)]
                T = int(e.get("steps") or e.get("length") or 0)
                if T <= 0:
                    continue
                nb = math.ceil(T / stride)
                n_u += 1
                n_w += int(mult)
                n_s += nb * int(mult)
        per_group[g] = {"stride": stride, "episodes_unique": n_u, "episodes_weighted": n_w,
                        "samples": n_s, "missing_files": missing}
        print(f"  {g:<9} stride={stride:<3} エピソード {n_u:>6}(重み付き {n_w:>6}) → 境界サンプル {n_s:>8}"
              + (f"  ★ リンク切れ {missing}" if missing else ""), flush=True)
        tot_samples += n_s
        tot_eps_u += n_u
        tot_eps_w += n_w
    if tot_samples == 0:
        print("★ サンプル 0", file=sys.stderr)
        return 1
    steps = math.ceil(tot_samples / a.batch)
    upd = steps // a.accum
    hours = steps * a.sec_per_step / 3600
    out = {"samples": tot_samples, "episodes_unique": tot_eps_u, "episodes_weighted": tot_eps_w,
           "batch": a.batch, "accum": a.accum, "steps": steps, "updates": upd,
           "sec_per_step": a.sec_per_step, "hours": round(hours, 2), "groups": per_group,
           "samples_per_weighted_episode": round(tot_samples / max(tot_eps_w, 1), 2)}
    print(f"1 エポック: 境界サンプル {tot_samples:,}(重み付き {tot_eps_w:,} 本 × 平均 "
          f"{out['samples_per_weighted_episode']} サンプル/本) / batch {a.batch} → "
          f"STEPS={steps:,} micro-step(更新 {upd:,} 回 @accum {a.accum}) ≈ {hours:.1f} 時間 @{a.sec_per_step}s/step",
          flush=True)
    print(f"STEPS={steps}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
