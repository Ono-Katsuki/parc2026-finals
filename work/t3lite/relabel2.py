#!/usr/bin/env python3
"""★ 11/21 先生の旗(置く側の NTOP / PLACE_SERVO / OVP など)だけを変えて、保存済みの束のラベルを付け直す。シムは回さない。
   relabel.py との違い: 同じ x の列に「旗なしの先生」と「旗ありの先生」を並べて走らせ、2 人の答えが違い、かつ保存済みの y が旗なしの先生の答えと合う(並進と指の差が 0.05 未満)コマだけ、旗ありの先生の答えに置き換える。
   保存の y が旗なしの先生と合わないコマ(本当の位置で動かした DAgger の束: 見えている位置と本当の位置で段が食い違う)は触らない(数だけ出す)。
   2 人の答えが同じコマは保存済みの y のまま(本当の位置で動かした DAgger の束は relabel.py では元のラベルに戻らない: old_u2 0.012・c2 0.032 → 全部を付け直すと旗と無関係の所まで変わる)。
   x は書き換えない。変わるコマが無い本は元のファイルへのリンクにする。出力は <out>/<元の束の名前>/<元のファイル名>(課題の名前の切り方を変えない)。
   usage: relabel2.py --data D1,D2 --out D --flags NTOP=.035,PLACE_SERVO=1,OVP=.02 [--stat N] [--shard k/n]
     --stat N: 各束から N 本だけ(乱数 0)読んで、変わるコマの割合と差の大きさを出す。書かない。
   環境変数は手本を作ったときと同じに(cadhd2.sh の並び)。旗は環境変数でなくこの引数で渡す(環境変数に入っていたら止める)。印 RELABEL2_DONE"""
import argparse, os, re, sys
from pathlib import Path
import numpy as np
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--flags", required=True); ap.add_argument("--stat", type=int, default=0); ap.add_argument("--shard", default="0/1"); ap.add_argument("--bddl", default="work/t3lite/gtr_bddl"); a = ap.parse_args()
FL = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.flags.split(",")}
for k in FL:
    assert hasattr(M, k), f"先生に無い旗 {k}"
    assert not os.environ.get(k), f"旗 {k} が環境変数に入っている(引数で渡す)"
BASE = {k: getattr(M, k) for k in FL}; NEW = {k: type(BASE[k])(v) for k, v in FL.items()}
def setf(d):
    for k, v in d.items(): setattr(M, k, v)
HFEAT = int(os.environ.get("HFEAT", 0)); RV2 = int(os.environ.get("RVIS2", 0)); RVIS = {0: (0.053, 0.052), 1: (0.040, 0.035)}; GATE = float(os.environ.get("SENSE_GATE", .012))
def otype(name): n = (name or "").lower().replace("_", " "); return np.array(["bowl" in n or "plate" in n, "white" in n and "bowl" in n], np.float32)
OBJ = {}
def obj_of(stem):
    if stem not in OBJ:
        p = Path(a.bddl) / f"{stem}.bddl"
        if not p.exists() and len(stem) >= 120: c = sorted(Path(a.bddl).glob(stem + "*.bddl")); p = c[0] if len(c) == 1 else p
        t = p.read_text() if p.exists() else ""
        gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", t, re.S); gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
        OBJ[stem] = gm[0][0] if gm else ""
    return OBJ[stem]
def mk(ob, fl):   # relabel.py と同じ先生の組み立て
    T = M.Teacher(); T.gate = GATE
    if RV2:
        rv = M.rvis_of(ob) if ob else (RVIS[int(fl[1])] if fl[0] else None); f2 = np.array([rv[0] / 0.05, rv[1] / 0.1] if rv else [0.0, 0.0], np.float32)
        if rv: T.rim = ((0.0, 0.0), 0.0); T.rimvis = (float(f2[0]) * 0.05, float(f2[1]) * 0.1)
    elif fl[0]: T.rim = ((0.0, 0.0), 0.0); T.rimvis = RVIS[int(fl[1])]
    return T
ks, kn = (int(v) for v in a.shard.split("/")); rng = np.random.default_rng(0)
nf = nch = fr = frch = flip = skip = 0; dsum = np.zeros(7); base_err = []
for d in a.data.split(","):
    fs = sorted(Path(d).glob("*.npz"))
    if a.stat: fs = [fs[i] for i in sorted(rng.choice(len(fs), min(a.stat, len(fs)), replace=False))]
    else: fs = fs[ks::kn]; od = Path(a.out) / Path(d).name; od.mkdir(parents=True, exist_ok=True)
    for p in fs:
        stem = re.sub(r"_\d+$", "", p.stem)
        if not a.stat and (od / p.name).exists(): continue
        z = np.load(p); x = z["x"]; y0 = z["y"]
        ob = obj_of(stem); fl = otype(ob) if ob else (x[0, 35:37].astype(np.float32) if x.shape[1] >= 37 else np.zeros(2, np.float32))
        setf(BASE); TA = mk(ob, fl); TB = mk(ob, fl)
        Y = y0.astype(np.float32).copy(); opn = False; off = None; ch = np.zeros(len(x), bool)
        for t in range(len(x)):
            xt = x[t].astype(np.float64).copy(); w = float(xt[6]); e = np.zeros(3); pl = xt[11:14].copy(); o0h = np.r_[xt[23:25], xt[29]]
            if HFEAT:
                opn = opn or w > .036; held = (xt[30] > 0 or M.held_by_fingers(w, float(xt[33]) / 1000 if t > 0 else None, opn)) and w > M.HW_LO
                r0 = xt[8:11].copy()
                if not held: off = r0.copy()
                elif xt[30] <= 0 and off is not None: r0 = off.copy()
                r0[2] = max(r0[2], xt[29] + .03) if held else min(r0[2], xt[29] + .01)
                xt[8:11] = r0
            oh = xt[8:11]
            for T in (TA, TB):
                if t > 0: T.wp = w - float(xt[33]) / 1000; T.zp = -float(xt[34]) / 1000
            setf(BASE); ya = TA.act(e, oh.copy(), pl.copy(), w, o0h.copy()); setf(NEW); yb = TB.act(e, oh.copy(), pl.copy(), w, o0h.copy()); setf(BASE)
            dl = np.asarray(yb, np.float64) - np.asarray(ya, np.float64)
            if a.stat: base_err.append(float(np.abs(np.asarray(ya) - y0[t])[[0, 1, 2, 6]].mean()))
            if np.abs(dl).max() > 1e-6:
                if np.abs(np.asarray(ya, np.float64) - y0[t])[[0, 1, 2, 6]].max() >= 0.05: skip += 1; continue
                ch[t] = True; Y[t] = np.asarray(yb, np.float32); Y[t, 3:6] = y0[t, 3:6]; dsum += np.abs(dl); flip += int((Y[t, 6] > 0) != (y0[t, 6] > 0))
        nf += 1; fr += len(x); frch += int(ch.sum()); nch += int(ch.any())
        if not a.stat:
            if ch.any(): np.savez_compressed(od / p.name, x=x, y=Y)
            else: os.symlink(os.path.realpath(p), od / p.name)
    if a.stat:
        print(f"{d}: {nf} 本(変わる本 {nch})・コマ {fr}(変わる {frch} = {100 * frch / max(fr, 1):.2f}%)・変わるコマの |差| の平均 x {dsum[0] / max(frch, 1):.3f} y {dsum[1] / max(frch, 1):.3f} z {dsum[2] / max(frch, 1):.3f} 指 {dsum[6] / max(frch, 1):.3f}・指の向きが変わる {flip}・触らない(保存の y が旗なしの先生と合わない){skip}・旗なしの先生と保存の y の差 {np.mean(base_err):.4f}", flush=True)
        nf = nch = fr = frch = flip = skip = 0; dsum = np.zeros(7); base_err = []
if not a.stat: print(f"本 {nf}(変わる本 {nch})・コマ {fr}(変わる {frch})・指の向きが変わる {flip}・触らない {skip}", flush=True)
print("RELABEL2_DONE", flush=True)
