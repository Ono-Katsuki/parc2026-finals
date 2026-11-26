#!/usr/bin/env python3
"""★ 11/10 合成の状態で先生の答えを増やす(シムは回さない、データ生成専用)。
   頭は椀・皿を自分から閉じ始めない(開いて止まった手で先生が閉じるコマ 1,757 のうち頭も閉じる 1)。縁へはゆっくり近づくので「閉じる高さの直前で開いたまま」のコマが 1 試行に数十、
   「閉じ始める」コマは 1 つ(その後は指が動くので見分けが付く)。頭が 1 回でも閉じ損ねると、その先(閉じる高さより下・指は開いて止まったまま)の手本が無い。
   先生の答えは x だけで決まる(relabel.py と同じ)ので、手本の各コマで手先を少し動かした状態を作り、同じ先生に答えさせる。
   usage: synth.py --data D1,D2 --out D [--shard k/n] [--check]   (環境変数は relabel.py と同じ)"""
import argparse, copy, os, sys
from pathlib import Path
import numpy as np
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--check", action="store_true"); ap.add_argument("--pgen", type=float, default=.25); ap.add_argument("--nt", type=int, default=2); a = ap.parse_args()
RVIS = {0: (0.053, 0.052), 1: (0.040, 0.035)}; GATE = float(os.environ.get("SENSE_GATE", .012)); k_, n_ = map(int, a.shard.split("/")); rng = np.random.default_rng(1000 + k_)
def put(x, d, held):   # 手先を d だけ動かしたときの x(mini4.see の並び)
    x = x.copy(); x[11:14] -= d; x[23:26] -= d; x[26:29] -= d; x[29] -= d[2]
    if held: x[10] = max(x[10], x[29] + .03)   # 持っている物は手と一緒に動く
    else: x[8:11] -= d
    x[14:17] = np.clip(x[8:11] / .03, -1, 1); x[17:20] = np.clip(x[11:14] / .03, -1, 1); x[20:23] = np.clip(x[8:11] / .012, -1, 1); return x
def ans(T, x, t):
    T2 = copy.copy(T); w = float(x[6])
    if t > 0: T2.wp = w - float(x[33]) / 1000; T2.zp = -float(x[34]) / 1000
    return T2.act(np.zeros(3), x[8:11].copy(), x[11:14].copy(), w, np.r_[x[23:25], x[29]])
def dzs(): return float(np.clip(rng.normal(0, .15), -1, 1)) if rng.random() < .5 else float(rng.uniform(-1, 1))
fs = [p for d in a.data.split(",") for p in sorted(Path(d).glob("*.npz"))]; fs = [p for i, p in enumerate(fs) if i % n_ == k_]; nf = nr = ns = 0; diffs = []; cnt = dict(gen=0, grasp=0, place=0)
for p in fs:
    out = Path(a.out) / p.parent.name; out.mkdir(parents=True, exist_ok=True); fp = out / p.name
    if fp.exists() and not a.check: continue
    try: z = np.load(p); x = z["x"].astype(np.float64); y0 = z["y"]
    except Exception: continue
    fl = x[0, 35:37]; T = M.Teacher(); T.gate = GATE; rim = bool(fl[0])
    if rim: T.rim = ((0.0, 0.0), 0.0); T.rimvis = RVIS[int(fl[1])]
    XS, YS, Y = [], [], []
    def add(xn, t, k): XS.append(xn); YS.append(ans(T, xn, t)); cnt[k] += 1   # 答えはその時点の先生(掴み直しの数えを引き継ぐ)に合成の x を渡して作る
    for t in range(len(x)):
        xt = x[t]; w = float(xt[6]); held = xt[39] > 0
        if t > 0: T.wp = w - float(xt[33]) / 1000; T.zp = -float(xt[34]) / 1000
        if t > 0 and T.up == 0:
            if rng.random() < a.pgen: add(put(xt, rng.normal(0, [.012, .012, .008]), held), t, "gen")   # どのコマでも: 手先を 1cm ほどずらす
            if not held and w > .036:   # 掴む高さの前後(閉じる高さの 1.2cm 下 〜 2cm 上)・指は開いて止まっている
                gz = xt[10] + (RVIS[int(fl[1])][1] - M.RIM_D if rim else M.GRASP_DZ); rxy = abs(np.linalg.norm(xt[8:10]) - RVIS[int(fl[1])][0]) if rim else np.linalg.norm(xt[8:10])
                if rxy < .04 and -gz < .06:
                    for _ in range(a.nt):
                        xn = put(xt, np.r_[rng.normal(0, .006, 2), rng.uniform(-.012, .02) + gz], False); xn[33] = 0; xn[34] = dzs(); xn[38] = 1; add(xn, t, "grasp")
            if held and np.linalg.norm(xt[11:13] - xt[8:10]) < .06:   # 置く高さの前後(開く高さの 1cm 下 〜 5cm 上)
                xn = put(xt, np.r_[rng.normal(0, .01, 2), rng.uniform(-.01, .05) + xt[13] + M.PLACE_DZ - xt[10]], True); xn[34] = dzs(); add(xn, t, "place")
        Y.append(T.act(np.zeros(3), xt[8:11].copy(), xt[11:14].copy(), w, np.r_[xt[23:25], xt[29]]))
    nf += 1; nr += len(x); ns += len(XS)
    if a.check: diffs.append(float(np.abs(np.stack(Y) - y0).mean()))
    elif XS: np.savez_compressed(fp, x=np.stack(XS).astype(np.float32), y=np.stack(YS).astype(np.float32))
    if a.check and nf >= 40: break
print("SYNTH_DONE", a.shard, "試行", nf, "元のコマ", nr, "合成", ns, cnt, "付け直しとの差", round(float(np.mean(diffs)), 5) if diffs else "-", flush=True)
