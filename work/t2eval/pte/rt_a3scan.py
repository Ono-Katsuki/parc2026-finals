#!/usr/bin/env python3
"""★ 11/20 均す鎖の次の段を決めるための机上の点検(再生なし)。前の段の結果を「失敗」「成功したが採れない」に分け、作り手ごとに、
   σ を変えて均した指令の 3 階差分が元以下になる本の数を数える(= その σ で採れる本の上限。再生の成否は別)。
   usage: RT_SET=t1 rt_a3scan.py <前の段の名前(, 区切り)> [σ の並び 既定 2.5,3.0,3.5,4.0,4.5,5.5] [--pad 15]"""
import collections, json, sys
import numpy as np
import rt_smooth as S


def sm(act, sg):
    r = int(np.ceil(3 * sg)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sg) ** 2); k /= k.sum()
    x6 = act[:, :6].astype(np.float64); pad = np.concatenate([np.repeat(x6[:1], r, 0), x6, np.repeat(x6[-1:], r, 0)])
    o = act.copy(); o[:, :6] = np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(6)], 1); return o


def main():
    names = sys.argv[1].split(","); sgs = [float(v) for v in (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "2.5,3.0,3.5,4.0,4.5,5.5").split(",")]
    npad0 = int(sys.argv[sys.argv.index("--pad") + 1]) if "--pad" in sys.argv else 15
    P = dict(S.pairs()); C = collections.defaultdict(lambda: collections.Counter())
    for x in S.rows(names):
        on = x[0]; d = x[3]
        if d["ok"] and d.get("take"): continue
        grp = "成功・採れない" if d["ok"] else "失敗"; mk = on.split("__")[0]
        z = np.load(P[on], allow_pickle=True); act = np.asarray(z["action_0"], np.float32); zo = np.load(S.ORIG / on, allow_pickle=True)
        npad = max(0, min(npad0, int(json.loads(str(zo["meta"]))["episodes"][0]["steps"]) - len(act)))
        if npad: tail = np.repeat(act[-1:], npad, 0); tail[:, :6] = 0.0; act = np.concatenate([act, tail])
        ao = S.a3(zo["action_0"]); C[(grp, mk)]["n"] += 1
        for sg in sgs:
            if S.a3(sm(act, sg)) <= ao: C[(grp, mk)][sg] += 1
    print("群・作り手  本数  " + "  ".join(f"σ{sg}" for sg in sgs) + "  (指令の 3 階差分が元以下の本数)")
    for key in sorted(C):
        c = C[key]; print(f"  {key[0]} {key[1]:12s} {c['n']:5d}  " + "  ".join(f"{c[sg]:4d}" for sg in sgs))


if __name__ == "__main__":
    main()
