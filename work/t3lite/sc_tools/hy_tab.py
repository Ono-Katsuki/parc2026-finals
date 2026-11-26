#!/usr/bin/env python3
"""rimc の 3 つ目の出力(取っ手の向きの y 成分)の検証コマでの当たり方。 usage: hy_tab.py <feats.npz> <rimc.pt.va.npz> [しきい=.6] [R=.044]
   u = 手のいる側(手 − 原点 の y の符号)。真 q = u·HY(> .8: 取っ手が手の側 = 付け根をつまむ / < −.8: 反対側 = 良い)。予測 p = u·出力。
   サーバと同じ門(valid ロジット > 0・|x| < 35mm・|手 − 原点 − u·R| < 50mm)を通ったコマだけ。3 連続コマの平均でも数える。"""
import sys, numpy as np
Z = np.load(sys.argv[1], allow_pickle=True); V = np.load(sys.argv[2]); th = float(sys.argv[3]) if len(sys.argv) > 3 else .6; R = float(sys.argv[4]) if len(sys.argv) > 4 else .044
Y, iva = V["Y"], V["iva"]; E, O, L, T, AX = Z["E"][iva], Z["O"][iva], Z["L"][iva], Z["T"][iva], Z["AX"][iva]; names = [str(v) for v in Z["names"]]
d = (O[:, :2] - AX[:, :2]).astype(np.float64); r = np.hypot(d[:, 0], d[:, 1]); HY = np.where(r > .008, d[:, 1] / np.maximum(r, 1e-6), 0.0); mug = r > .008
u = np.where(E[:, 1] - O[:, 1] >= 0, 1.0, -1.0); gate = (Y[:, 1] > 0) & (np.abs(E[:, 0] - O[:, 0]) < .035) & (np.abs(E[:, 1] - O[:, 1] - u * R) < .05)
q = u * HY; p = u * Y[:, 2]; h = L[:, 4]
print(f"検証コマ {len(iva)}・マグ {int(mug.sum())}・門を通る {int(gate.sum())}(マグ {int((gate & mug).sum())}・椀 {int((gate & ~mug).sum())})")
def tab(tag, m, pp):
    for nm, mm in (("取っ手が手の側 q>.8", q > .8), ("斜め手の側 .5<q≤.8", (q > .5) & (q <= .8)), ("横 |q|≤.5", np.abs(q) <= .5), ("斜め反対 −.8≤q<−.5", (q < -.5) & (q >= -.8)), ("反対側 q<−.8", q < -.8)):
        k = m & mug & mm
        if k.sum(): print(f"  {tag} {nm:22s} n {int(k.sum()):5d} 返す(p>{th}) {float((pp[k] > th).mean()):.3f}  p 中央 {np.median(pp[k]):+.2f}")
    k = m & ~mug
    if k.sum(): print(f"  {tag} 椀                     n {int(k.sum()):5d} 返す(p>{th}) {float((pp[k] > th).mean()):.4f}  |p| 90% {np.percentile(np.abs(pp[k]), 90):.2f}")
tab("1 コマ・全部の高さ", gate, p)
for lo, hi in ((.06, 1), (.03, .06), (-1, .03)): tab(f"1 コマ・縁の上 {lo * 100:.0f}〜{hi * 100:.0f}cm", gate & (h >= lo) & (h < hi), p)
# 3 連続コマ(同じ課題・コマ番号が続く・全部門を通る)の平均
ok = gate[:-2] & gate[1:-1] & gate[2:] & (np.diff(iva)[:-1] == 1) & (np.diff(iva)[1:] == 1) & (T[:-2] == T[2:]) & (u[:-2] == u[2:])
p3 = np.r_[(p[:-2] + p[1:-1] + p[2:]) / 3, 0, 0]; m3 = np.r_[ok, False, False]
tab("3 コマ平均・全部の高さ", m3, p3); tab("3 コマ平均・縁の上 6cm〜", m3 & (h >= .06), p3)
for n in sorted(set(T[mug])):
    k = m3 & mug & (T == n); a = k & (q > .8); b = k & (q < -.5)
    print(f"  {names[n][:60]:60s} 手の側 n {int(a.sum()):4d} 返す {float((p3[a] > th).mean()) if a.sum() else float('nan'):.3f} | 反対 n {int(b.sum()):4d} 誤って返す {float((p3[b] > th).mean()) if b.sum() else float('nan'):.3f}")
