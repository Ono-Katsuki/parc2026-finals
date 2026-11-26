#!/usr/bin/env python3
"""頭に聞く その 2(11/23・sim もサーバも回さない。頭の MLP だけ cpu): 探針 px の記録した入力 x に、置き場の真上でだけ掛ける入力の直しの案を当てて、
   「持って上がったあと、指の出力が初めて開き(g < 0)になる step」が記録(直しなし)からどれだけ動くかを、回ごとに出す(開いた先は追えない = 開ループの目安)。
   直しを掛ける条件(掛け金。x だけから決まる): 水平のずれの読み |物 − 置き場| < 4cm かつ 頭の見る物の高さ(物 − 置き場)≤ 14cm。一度立ったらその回の持っている間は立てたまま。
   案:
     zk<K>   = ZL を min(ZL, 置き場 + K cm) に(下限と「ZL − 手」の両方。zp_patch.py と同じ置き換え)
     fl      = 下限だけ外す(頭の見る物の高さ = クランプの前の本当の読み)
     f<F>    = 下限を ZL + F cm に下げる(今は ZL + 3cm。「上がった」の読み = 物 − ZL > 2cm は保つ)
     hs<a>   = 頭の見る物の高さを a cm 下げる(下限は掛けたあとに引く)
     zs<a>   = 「ZL − 手」だけ a cm 下げる
     lf0     = 浮きの読みを 0
     m0      = 水平のずれを 0(置き場の読みを物の真下へ)
   出す数: 記録の離し t・そのときのクランプ前の高さ oz、案ごとの「初めて開く t(記録との差)・そのときの oz」。持っている間に一度も開かなければ —。
   usage: hx_probe.py <版(px)> <組_k …> [-a](-a: 記録と 2 step 以上違う回だけでなく全部の回を出す)"""
import sys, numpy as np, torch
sys.path.insert(0, "/Users/USER/dev/PARC2026_pre/work/t3lite/sc_tools"); import hx_lib as L
a = [x for x in sys.argv[1:] if not x.startswith("-")]; ALL = "-a" in sys.argv; ver = a[0]; H, mu, sd, hd = L.head()
def out(X):
    with torch.no_grad(): return H((torch.as_tensor(np.asarray(X, np.float32)) - mu) / sd)[:, 6].numpy()
def seth(x, z):   # 物 − 手 の高さを z に(切った写しも)
    x[10] = z; x[16] = np.clip(z / .03, -1, 1); x[22] = np.clip(z / .012, -1, 1)
def zk(K):
    def f(x, oz):
        d = x[29] - x[13]; k = min(d, K); x[29] = k + x[13]; seth(x, max(oz, k + .03) + x[13])
    return f
def fl(x, oz): seth(x, oz + x[13])
def ff(F):   # 下限を ZL + F に下げる(「上がった」の読み = 物 − ZL > 2cm は保つ)
    def f(x, oz): seth(x, max(oz, x[29] - x[13] + F) + x[13])
    return f
def hs(A):
    def f(x, oz): seth(x, x[10] - A)
    return f
def zs(A):
    def f(x, oz): x[29] -= A
    return f
def lf0(x, oz): x[30] = 0.0
def m0(x, oz):
    for i, j in ((11, 8), (12, 9)): x[i] = x[j]; x[i + 6] = np.clip(x[i] / .03, -1, 1)
T = [("zk3.5", zk(.035)), ("zk2", zk(.02)), ("zk1", zk(.01)), ("fl", fl), ("f2.5", ff(.025)), ("f2.2", ff(.022)), ("hs0.5", hs(.005)), ("hs1", hs(.01)), ("hs1.5", hs(.015)), ("hs2", hs(.02)), ("zs1", zs(.01)), ("zs2", zs(.02)), ("lf0", lf0), ("m0", m0)]
S = {k: [] for k, _ in T}; n = 0
print("案: " + " ".join(k for k, _ in T))
for sk in a[1:]:
    for j, E in L.eps(ver, sk):
        zg = None; up = False; run = []; best = []
        for d in E:   # 持って上がった連なりのうち、一番長いもの(= 運び〜離し)
            if not d["held"]:
                if len(run) > len(best): best = run
                run = []; zg = None if d["w"] > .03 else zg; up = False; continue
            if zg is None: zg = d["e"][2]
            if d["e"][2] - zg > .03: up = True
            if up and d.get("pb") and "x" in d: run.append(d)
        if len(run) > len(best): best = run
        if len(best) < 5: continue
        X = np.array([d["x"] for d in best], np.float32); oz = np.array([d["pb"]["oz"] for d in best]); g0 = out(X); chk = float(np.abs(g0 - np.array([d["g"] for d in best])).max())
        near = (np.hypot(X[:, 8] - X[:, 11], X[:, 9] - X[:, 12]) < .04) & (X[:, 10] - X[:, 13] <= .14); lat = np.maximum.accumulate(near)
        r0 = np.where(g0 < 0)[0]; t0 = int(r0[0]) if len(r0) else None; row = []; show = ALL; hl = False
        if t0 is None and best[-1]["t"] < E[-1]["t"]: t0 = len(best); hl = True   # 持っている間は開かず、「持っている」が落ちた step で離した回(浮きの読みが ≤ 0 に落ちた = 置けたあとの枝)
        for k, f in T:
            Y = X.copy()
            for i in np.where(lat)[0]: f(Y[i], float(oz[i]))
            r = np.where(out(Y) < 0)[0]; t1 = int(r[0]) if len(r) else None
            if t0 is None or t1 is None: row.append(f"{k} " + ("同" if t0 == t1 else "—" if t1 is None else f"開 t={best[t1]['t']}")); show = show or t0 != t1; continue
            S[k].append(t1 - t0); row.append(f"{k} {t1 - t0:+d}({oz[t1] * 100:.1f})"); show = show or abs(t1 - t0) >= 2
        n += 1
        if show:
            dd = float(np.median([d["pb"]["dd"] for d in best])) * 100; la = np.where(lat)[0]
            print(f"{sk} {str(j['task'])[:40]:40s} ep{j['ep']} {'done' if j['done'] else '----'}{'衝' if j['collided'] else '  '} {j['steps']:3d} 段差 {dd:+5.1f} | 掛け金 t={best[int(la[0])]['t'] if len(la) else '—'} 記録の離し " + (f"t={best[-1]['t'] + 1}(held 落ち)" if hl else f"t={best[t0]['t']} oz {oz[t0] * 100:.1f}" if t0 is not None else "なし") + f" 検算 {chk:.3f}")
            print("      " + " ".join(row))
print(f"合計 {n} 本 | 離しの step の差(記録も案も開いた回): " + " ".join(f"{k} 合計 {sum(v):+d}・早まる回 {sum(1 for x in v if x <= -2)}・遅れる回 {sum(1 for x in v if x >= 2)}" for k, v in S.items()))
