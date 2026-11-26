#!/usr/bin/env python3
"""★ 11/20 均す鎖の後段。前の段(σ3.5 → 3.0 → 2.5)で「再生は成功・衝突なしだが、行動の 3 階差分が元より大きくて採れなかった」本だけを、もっと強い σ で均し直す。
   きっかけ: T1 の主力(ppds8 = π の自己ロールアウト)は元の手本が既に均してあり、成功 68% のうち採れるのは 37%(落ちる理由は全部 3 階差分。採点の手先 jerk でも落ちた本は +27%)。
   採る基準(成功・衝突なし・3 階差分 ≤ 元・step ≤ 元)は変えない。強く均した版が再生で通るかどうかだけを足す。走っている鎖(rt_smchain2.sh)と rt_smooth.py には触らない。
   usage: RT_SET=t1 rt_smhi.py <名前> --sigma 4.5 --from <前の段の名前(, 区切り)> [--pad 15] [--stride N --offset k] [--limit N] [--maker 接頭辞]
   出力 rt/<名前>/src/*.npz・<名前>.json・.txt(rt_replay.sh <名前> で再生)   印 RT_SMHI_DONE"""
import argparse, json
from pathlib import Path

import numpy as np

import rt_smooth as S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--sigma", type=float, required=True); ap.add_argument("--from", dest="frm", required=True)
    ap.add_argument("--pad", type=int, default=15); ap.add_argument("--stride", type=int, default=1); ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--maker", default="")
    a = ap.parse_args(); P = dict(S.pairs())
    X = [x for x in S.rows(a.frm.split(",")) if x[3]["ok"] and not x[3].get("take") and x[0].startswith(a.maker)]   # 成功したが採れなかった本
    D = S.R / a.name; (D / "src").mkdir(parents=True, exist_ok=True)
    r = int(np.ceil(3 * a.sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / a.sigma) ** 2); k /= k.sum(); rep = {}; st = []
    for i, x in enumerate(sorted(X, key=lambda x: x[0])):
        on = x[0]; rm = P[on]
        if i % a.stride != a.offset: continue
        z = np.load(rm, allow_pickle=True); m = json.loads(str(z["meta"]))
        if m["task_id"] in rep: continue
        act = np.asarray(z["action_0"], np.float32); zo = np.load(S.ORIG / on, allow_pickle=True)
        npad = max(0, min(a.pad, int(json.loads(str(zo["meta"]))["episodes"][0]["steps"]) - len(act)))
        if npad: tail = np.repeat(act[-1:], npad, 0); tail[:, :6] = 0.0; act = np.concatenate([act, tail])
        x6 = act[:, :6].astype(np.float64); pad = np.concatenate([np.repeat(x6[:1], r, 0), x6, np.repeat(x6[-1:], r, 0)])
        sm = act.copy(); sm[:, :6] = np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(6)], 1).astype(np.float32)
        dst = D / "src" / Path(rm).name
        np.savez_compressed(dst, meta=json.dumps({"task_id": m["task_id"], "smooth_of": rm, "orig": on, "sigma": a.sigma}), action_0=sm)
        rep[m["task_id"]] = [str(dst), 0]; st.append((S.a3(zo["action_0"]), x[3]["a3"], S.a3(sm)))
        if a.limit and len(rep) >= a.limit: break
    (D / f"{a.name}.json").write_text(json.dumps(rep)); (D / f"{a.name}.txt").write_text("\n".join(rep) + "\n")
    s = np.array(st) if st else np.zeros((1, 3))
    print(f"成功したが採れなかった {len(X)} 本のうち {len(rep)} 本 → {D}/{a.name}.json σ={a.sigma}  3 階差分(中央) 元 {np.median(s[:, 0]):.5f} / 前の段の再生 {np.median(s[:, 1]):.5f} / 均した指令 {np.median(s[:, 2]):.5f}"
          f"  指令 ≤ 元 {int((s[:, 2] <= s[:, 0]).sum())}/{len(s)}")
    print("RT_SMHI_DONE")


if __name__ == "__main__":
    main()
