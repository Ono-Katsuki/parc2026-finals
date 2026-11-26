#!/usr/bin/env python3
"""★ 11/24 夕 案 B: 頭を「持っている」(x[39])の誤りに強くする学習用に、古い束の held に誤りを混ぜた写しを作る。シムは回さない。元の束は書き換えない。
   誤りの種類(回ごとに 1〜3 個):
     a 立ち遅れ  : held が 0→1 に立つ所を 1〜5 step 遅らせる
     b 中抜け    : 10 step 以上続く持ちの途中に 1〜8 step の 0 を挟む
     c 空読み    : 立つ 2〜10 step 前に 1〜3 step の 1 を置く
     d 早落ち    : 掴み損ね(持ちの後に指が開き切り、その後もう一度立つ = 元の回で掴み直しがあった持ち)を、立ってから 1〜5 step で 0 に落とす
   held に連動する次元は mini4.see(work/t3lite/mini4.py:141–148)と同じ式で作り直す:
     持っていない: off = oh − e・水平は見当(x[23:25])から ±SENSE_CLIP・ZL は指 > 3cm なら oh の高さ・高さは ZL + 0.01 以下
     持っている  : lf ≤ 0 なら oh = off・高さは ZL + 0.03 以上
     r0 = x[8:11]、clip(r0/.03) = x[14:17]、clip(r0/.012) = x[20:23]、ZL − 手先 = x[29](手先の高さは −x[25] + 定数 = 見当が回の中で一定)
   補正器の生の読みは束に残っていないので、各コマの保存の r0 を生の読みの代わりにする(HOLDC は保存の r0 に入っている = 掛け直さない)。
   作り直すのは誤りの窓の中と、その後ろで状態(off・ZL)が保存と揃うまでの区間だけ(それより外は保存のまま。窓の直前の off・ZL は保存の x から取る)。
   ラベル: 先生(mini_dagger.Teacher)は held を直接は読まないが、oh(= r0)と ZL(o0h の高さ)から「持ち上げた」を決める(mini_dagger.py:73)ので、held の誤りで答えが変わる。
     --label keep(既定): a・b・c は保存の y のまま(= 正しい held のときの先生の答え。入力の誤りに引きずられない頭を学ぶ)。d の切ったコマだけ relabel2.py の差分の形で付け直す
                         (保存の y が「保存の x の先生」と合うコマだけ「誤りを混ぜた x の先生」の答えに。回転 3 軸は保存のまま)。
     --label diff      : a〜d 全部を差分の形で付け直す(誤りに従う頭になるので、比べる用)。
   usage: relabel_noise.py --data D1,D2 --out work/t3lite/hnet/noise [--frac .4] [--seed 0] [--types abcd] [--label keep] [--check N] [--shard k/n]
     --check N: 各束から N 本だけ読み、(1) 誤りの窓の中の x が式を満たすか (2) 窓の後ろに延ばしたコマ数 (3) 先生の答えが変わるコマ数 を出す。書かない。
   環境変数は cadhd2.sh と同じ(無ければ下の既定を入れる)。印 RELABEL_NOISE_DONE"""
import os
for k, v in dict(SENSE_CLIP=".1", SENSE_GATE=".012", TFIX="1", DREF_CLIP=".04", PLACE_HYS="1", PLACE_NEAR=".04", BOW_TYPE="1", HFEAT="1", WIDE="1", MISSW=".002",
                 PLACE_CLIP=".005", RVIS2="1", RIMV_AX="1", MOVEOPEN="1", OPENDESC="1", CARRYH=".13", STALLOPEN="1", AEMA=".3", YHOLD="1", WIDEW=".0396", GOFS="1",
                 HDEB="3", HOLDC=".02", GOFSZ=".085", NROT="1", BOOKYC="90", CARRYG="1").items():
    os.environ.setdefault(k, v)
import argparse, re, sys, zlib
from pathlib import Path
import numpy as np
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="work/t3lite/hnet/noise"); ap.add_argument("--frac", type=float, default=.4)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--types", default="abcd"); ap.add_argument("--label", choices=["keep", "diff"], default="keep"); ap.add_argument("--check", type=int, default=0)
ap.add_argument("--shard", default="0/1"); ap.add_argument("--bddl", default="work/t3lite/gtr_bddl"); a = ap.parse_args()
CLIP = float(os.environ["SENSE_CLIP"]); GATE = float(os.environ["SENSE_GATE"]); RV2 = int(os.environ["RVIS2"]); RVIS = {0: (0.053, 0.052), 1: (0.040, 0.035)}; EPS = 1e-5
OBJ = {}
def obj_of(stem):   # relabel2.py と同じ
    if stem not in OBJ:
        p = Path(a.bddl) / f"{stem}.bddl"
        if not p.exists() and len(stem) >= 120: c = sorted(Path(a.bddl).glob(stem + "*.bddl")); p = c[0] if len(c) == 1 else p
        t = p.read_text() if p.exists() else ""
        gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", t, re.S); gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
        OBJ[stem] = gm[0][0] if gm else ""
    return OBJ[stem]
def otype(name): n = (name or "").lower().replace("_", " "); return np.array(["bowl" in n or "plate" in n, "white" in n and "bowl" in n], np.float32)
def mk(ob, fl):   # relabel2.py と同じ先生の組み立て
    T = M.Teacher(); T.gate = GATE
    if RV2:
        rv = M.rvis_of(ob) if ob else (RVIS[int(fl[1])] if fl[0] else None); f2 = np.array([rv[0] / 0.05, rv[1] / 0.1] if rv else [0.0, 0.0], np.float32)
        if rv: T.rim = ((0.0, 0.0), 0.0); T.rimvis = (float(f2[0]) * 0.05, float(f2[1]) * 0.1)
    elif fl[0]: T.rim = ((0.0, 0.0), 0.0); T.rimvis = RVIS[int(fl[1])]
    return T
def teach(x, ob, fl):   # 先生を x の列で e=0 に再生(relabel2.py と同じ。oh = r0、置き場 = r1、o0h = (見当の水平, ZL − 手先))
    T = mk(ob, fl); Y = []
    for t in range(len(x)):
        xt = x[t].astype(np.float64)
        if t > 0: T.wp = float(xt[6]) - float(xt[33]) / 1000; T.zp = -float(xt[34]) / 1000
        Y.append(T.act(np.zeros(3), xt[8:11].copy(), xt[11:14].copy(), float(xt[6]), np.r_[xt[23:25], xt[29]]))
    return np.asarray(Y, np.float32)
def runs(H):   # 1 の続く区間 [s, e)
    d = np.diff(np.r_[0, H.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
def inject(x, rng):   # → 新しい held・入れた誤り [(種類, 始め, 終わり)]
    H = x[:, 39] > .5; w = x[:, 6]; Hn = H.copy(); ev = []; R = runs(H)
    cand = []
    if "a" in a.types: cand += [("a", s, e) for s, e in R if e - s >= 2]
    if "b" in a.types: cand += [("b", s, e) for s, e in R if e - s >= 10]
    if "c" in a.types: cand += [("c", s, e) for s, e in R if s >= 4]
    if "d" in a.types:   # 掴み損ね: 持ちの終わりから 15 step 以内に指が開き切り(> 3.6cm)、その後にもう一度立つ
        for i, (s, e) in enumerate(R):
            if i + 1 < len(R) and e - s >= 2 and (w[e:min(e + 15, len(w))] > .036).any(): cand.append(("d", s, e))
    if not cand: return Hn, ev
    for j in rng.choice(len(cand), min(len(cand), int(rng.integers(1, 4))), replace=False):
        k, s, e = cand[j]
        if k == "a": n = int(rng.integers(1, 6)); n = min(n, e - s - 1); Hn[s:s + n] = False; ev.append((k, s, s + n))
        elif k == "b": n = int(rng.integers(1, 9)); b0 = int(rng.integers(s + 3, max(s + 4, e - n - 1))); b1 = min(b0 + n, e - 1); Hn[b0:b1] = False; ev.append((k, b0, b1))
        elif k == "c": g = int(rng.integers(2, 11)); n = int(rng.integers(1, 4)); c1 = max(s - g, 1); c0 = max(c1 - n, 1); Hn[c0:c1] = True; ev.append((k, c0, c1))
        else: n = int(rng.integers(1, 6)); Hn[s + n:e] = False; ev.append((k, s + n, e))
    return Hn, ev
def state_before(x, t):   # 窓の直前の状態(off = 掴む直前の「物 − 手」、ZL = 見当基準の高さ)。保存の x から
    E = -x[:, 25].astype(np.float64); off = None
    for u in range(t - 1, -1, -1):
        if x[u, 39] > .5 and x[u, 30] <= 0: off = x[u, 8:11].astype(np.float64).copy(); break   # 持ち(lf ≤ 0)の r0 は off そのもの
        if x[u, 39] <= .5: off = x[u, 8:11].astype(np.float64).copy(); break                    # 最後の「持っていない」コマの読み
    return off, (None if t == 0 else float(x[t - 1, 29]) + E[t - 1])
def step(xr, h, off, ZL, E):   # mini4.see(mini4.py:141–148)の 1 コマ。生の読み = 保存の r0
    oh = xr[8:11].astype(np.float64).copy(); lf = float(xr[30]); w = float(xr[6])
    if not h: off = oh.copy()
    elif lf <= 0 and off is not None: oh = off.copy()
    if CLIP and not h: oh[:2] = xr[23:25] + np.clip(oh[:2] - xr[23:25], -CLIP, CLIP)
    if ZL is None or (not h and w > .03): ZL = float(oh[2]) + E
    zl = ZL - E; oh[2] = max(oh[2], zl + .03) if h else min(oh[2], zl + .01)
    return oh, zl, off, ZL
def windows(ev):   # 誤りの区間を重なりで併せる
    W = []
    for s, e in sorted((s, e) for _, s, e in ev):
        if e <= s: continue
        if W and s <= W[-1][1]: W[-1][1] = max(W[-1][1], e)
        else: W.append([s, e])
    return W
def rebuild(x, Hn, W):   # 誤りの窓の中だけを新しい held で作り直す。窓の外は保存のまま(元の束の中の古い食い違いを持ち込まない)
    xn = x.astype(np.float64).copy(); E = -xn[:, 25]; cont = []
    for s, e in W:
        off, ZL = state_before(x, s)
        for t in range(s, e):
            oh, zl, off, ZL = step(x[t], bool(Hn[t]), off, ZL, E[t])
            xn[t, 8:11] = oh; xn[t, 14:17] = np.clip(oh / .03, -1, 1); xn[t, 20:23] = np.clip(oh / .012, -1, 1); xn[t, 29] = zl; xn[t, 39] = float(Hn[t])
        t = e   # 窓の後ろ: 状態(off・ZL)が保存と揃うまで式で進め続ける(揃ったコマから先は保存のまま)
        while t < len(x) and not any(s2 <= t < e2 for s2, e2 in W):
            oh, zl, off, ZL = step(x[t], bool(Hn[t]), off, ZL, E[t]); dv = max(float(np.abs(oh - x[t, 8:11]).max()), abs(zl - float(x[t, 29])))
            if dv < 1e-6: break
            xn[t, 8:11] = oh; xn[t, 14:17] = np.clip(oh / .03, -1, 1); xn[t, 20:23] = np.clip(oh / .012, -1, 1); xn[t, 29] = zl; t += 1
        cont.append(t - e)
    return xn.astype(np.float32), cont
def check_formula(xn, W, cont):   # 誤りの窓と、その後ろの作り直した区間が式を満たすか
    bad = 0; E = -xn[:, 25].astype(np.float64)
    for (s, e), c in zip(W, cont):
        e = e + c
        for t in range(s, e):
            h = xn[t, 39] > .5; r = xn[t, 8:11]; zl = xn[t, 29]
            ok = (r[2] >= zl + .03 - EPS) if h else (r[2] <= zl + .01 + EPS and np.all(np.abs(r[:2] - xn[t, 23:25]) <= CLIP + EPS))
            ok = ok and np.allclose(xn[t, 14:17], np.clip(r / .03, -1, 1), atol=1e-6) and np.allclose(xn[t, 20:23], np.clip(r / .012, -1, 1), atol=1e-6)
            if t > s and not (not h and xn[t, 6] > .03): ok = ok and abs((xn[t, 29] + E[t]) - (xn[t - 1, 29] + E[t - 1])) < 1e-4   # ZL は「持っていない かつ 指 > 3cm」以外では動かない
            if t > s and h and xn[t - 1, 39] > .5 and xn[t, 30] <= 0 and xn[t - 1, 30] <= 0: ok = ok and np.allclose(xn[t, 8:10], xn[t - 1, 8:10], atol=1e-6)   # lf ≤ 0 の持ちの間は水平が off のまま
            bad += int(not ok)
    return bad
ks, kn = (int(v) for v in a.shard.split("/")); rng = np.random.default_rng(a.seed)
tot = dict(eps=0, noisy=0, fr=0, frh=0, ev={k: 0 for k in "abcd"}, evfr={k: 0 for k in "abcd"}, relab=0, skip=0, cont=[], bad=0, tdiff={k: 0 for k in "abcd"})
for d in a.data.split(","):
    fs = sorted(Path(d).glob("*.npz"))
    if a.check: fs = [fs[i] for i in sorted(np.random.default_rng(0).choice(len(fs), min(a.check, len(fs)), replace=False))]
    else: fs = fs[ks::kn]; od = Path(a.out) / Path(d).name; od.mkdir(parents=True, exist_ok=True)
    for p in fs:
        if not a.check and (od / p.name).exists(): continue
        z = np.load(p); x = z["x"]; y0 = z["y"]; assert x.shape[1] == 40, (p, x.shape)
        prng = np.random.default_rng([a.seed, zlib.crc32(p.name.encode())])   # 本ごとに決まる乱数(並べ方・シャードに依らない)
        tot["eps"] += 1; tot["fr"] += len(x)
        noisy = prng.random() < a.frac
        Hn, ev = inject(x, prng) if noisy else (x[:, 39] > .5, [])
        if not ev:
            if not a.check: os.symlink(os.path.realpath(p), od / p.name)
            continue
        tot["noisy"] += 1; W = windows(ev); xn, cont = rebuild(x, Hn, W); tot["cont"] += cont; tot["frh"] += int((Hn != (x[:, 39] > .5)).sum())
        for k, s, e in ev: tot["ev"][k] += 1; tot["evfr"][k] += e - s
        stem = re.sub(r"_\d+$", "", p.stem); ob = obj_of(stem); fl = otype(ob) if ob else x[0, 35:37].astype(np.float32)
        Y = y0.copy()
        ya = teach(x, ob, fl); yb = teach(xn, ob, fl); dif = np.abs(yb - ya)[:, [0, 1, 2, 6]].max(1) > 1e-6; okA = np.abs(ya - y0)[:, [0, 1, 2, 6]].max(1) < .05
        for k, s, e in ev: tot["tdiff"][k] += int(dif[s:e].sum())
        tgt = np.zeros(len(x), bool)
        for k, s, e in ev:
            if a.label == "diff" or k == "d": tgt[s:e] = True
        ch = tgt & dif & okA; tot["skip"] += int((tgt & dif & ~okA).sum()); tot["relab"] += int(ch.sum()); Y[ch, :3] = yb[ch, :3]; Y[ch, 6] = yb[ch, 6]
        if a.check: tot["bad"] += check_formula(xn, W, cont)
        else: np.savez_compressed(od / p.name, x=xn, y=Y)
    print(f"{d}: 本 {tot['eps']}・誤りを入れた本 {tot['noisy']}・コマ {tot['fr']}(held を変えた {tot['frh']})| 誤り 数 {tot['ev']} コマ {tot['evfr']} | 先生の答えが変わるコマ(誤りの区間){tot['tdiff']} | 付け直した {tot['relab']}・保存の y が先生と合わず触らない {tot['skip']}"
          + (f" | 作り直した区間で式に合わないコマ {tot['bad']} | 窓の後ろに延ばしたコマ: 窓 {len(tot['cont'])} 個・延ばさず揃った {sum(c == 0 for c in tot['cont'])}・中央 {np.median(tot['cont'] or [0]):.0f}・最大 {max(tot['cont'] or [0])}・合計 {sum(tot['cont'])}" if a.check else ""), flush=True)
    tot = dict(eps=0, noisy=0, fr=0, frh=0, ev={k: 0 for k in "abcd"}, evfr={k: 0 for k in "abcd"}, relab=0, skip=0, cont=[], bad=0, tdiff={k: 0 for k in "abcd"})
print("RELABEL_NOISE_DONE", flush=True)
