#!/usr/bin/env python3
"""★ 11/21 測定専用(後回し #4): 什器だけの課題 12 × 2 本を「段」で読む。本ごとに 3 つを突き合わせる:
     結果          work/t3lite/fxh/<名>_{0,1}.json            (成功 = done かつ 衝突なし)
     サーバの記録  work/t3lite/fxh/<頭>_flog.<ポート>          (fxl_patch.py の口: 型の頭の出力・読み手の答え・触れる点 A・向かう先 B・手首)
     本当の点      work/t3lite/fxh/fxgt/<名>_{0,1}.jsonl       (eval_t3_policy.py の口: fx_pts.points と本当のカメラ行列)
   段: 型(本当の型 と 頭の選んだ型)→ 点が読めたか → A の誤差(サーバ = 推定カメラで戻した点)と、同じ答えを本当のカメラで戻した誤差(差がカメラの推定の分)
       → 向かう向きの誤差 → 手首の向きの誤差 → 成功。型 0 = 未対応(レンジを閉じる)は別に数える。
   usage: fx_read.py <名> [<名> …] [--rows]      名 = <頭>_<組>(例 fxl_fx951)。組 fx → ポート 9165・9166、fx951 → 9167・9168、fx952 → 9169・9170(zf4.sh・zf5.sh の割り当て)"""
import json, re, sys
from pathlib import Path
import numpy as np
F = Path(__file__).resolve().parent / "fxh"; PORT = {"fx": 9165, "fx951": 9167, "fx952": 9169}; wr = lambda a, m=180: (a + m / 2) % m - m / 2
rows_on = "--rows" in sys.argv; names = [a for a in sys.argv[1:] if not a.startswith("--")]
def deproj(ans, key, CM, H, W):   # サーバの d3 と同じ式(画像は 180° 回して読ませている)
    m = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans or "")
    if not m: return None
    c, r, z = [float(m.group(k)) for k in (1, 2, 3)]; u = W - 1 - c / 1000 * W; v = r / 1000 * H; z /= 1000
    A = np.array([[CM[0, 0] - u * CM[2, 0], CM[0, 1] - u * CM[2, 1]], [CM[1, 0] - v * CM[2, 0], CM[1, 1] - v * CM[2, 1]]]); b = -np.array([(CM[0, 2] - u * CM[2, 2]) * z + CM[0, 3] - u * CM[2, 3], (CM[1, 2] - v * CM[2, 2]) * z + CM[1, 3] - v * CM[2, 3]])
    return np.r_[np.linalg.solve(A, b), z]
def ang(a, b):
    a, b = np.asarray(a)[:2], np.asarray(b)[:2]; n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b / n, -1, 1)))) if n > 1e-9 else float("nan")
def load(name):
    head, st = name.rsplit("_", 1); out = []
    for k in (0, 1):
        res = {(r["task"], r["ep"]): r for r in json.load(open(F / f"{name}_{k}.json"))}
        gt = [json.loads(l) for l in open(F / "fxgt" / f"{name}_{k}.jsonl")]
        eps = []; fp = F / f"{head}_flog.{PORT[st] + k}"
        for l in (open(fp) if fp.exists() else []):
            d = json.loads(l)
            if d["ev"] == "type": eps.append({"type": d})
            elif eps: eps[-1][d["ev"]] = d
        if len(eps) == len(gt) + 1 and eps[0]["type"].get("q", "").startswith("pick up the object and place it on the table") and "t0" not in eps[0]: eps = eps[1:]   # 起動時の試し呼び(本ではない)
        if not (len(res) == len(gt) == len(eps)): print(f"★ {name}_{k}: 本数が合わない 結果 {len(res)} 本当の点 {len(gt)} 記録 {len(eps)}(順番で突き合わせるので読まない)"); continue
        for g, e in zip(gt, eps):
            r = res[(g["task"], g["ep"])]; H, W = g.get("hw", [128, 128]); CM = np.array(g["cam"]); d = {"task": g["task"], "ep": g["ep"], "vtag": g.get("vtag"), "mode": g["mode"], "k": e["type"]["k"], "ok": bool(r["done"] and not r["collided"]), "done": bool(r["done"]), "col": bool(r["collided"]), "steps": r["steps"], "q": e["type"].get("q", "")}
            d["pt"] = "pt" in e; d["fell"] = d["k"] != 0 and not d["pt"]   # 型は什器と読んだのに点が読めず掴んで置く側へ落ちた
            if g["A"] is not None:
                At, Bt = np.array(g["A"]), np.array(g["B"])
                if d["pt"]:
                    As, Bs = np.array(e["pt"]["A"]), np.array(e["pt"]["B"]); d.update(dA=float(np.linalg.norm((As - At)[:2]) * 100), dz=float((As - At)[2] * 100), dang=ang(Bs - As, Bt - At), dyaw=float(abs(wr(e["pt"]["yth"] - g["yaw"]))))
                a2, b2 = deproj(e["type"]["ansf"], "pick", CM, H, W), deproj(e["type"]["ansf"], "place", CM, H, W)
                if a2 is not None: d["dA_true"] = float(np.linalg.norm((a2 - At)[:2]) * 100)
                if a2 is not None and b2 is not None: d["dang_true"] = ang(b2 - a2, Bt - At)
            out.append(d)
    return out
md = lambda v: float(np.median(v)) if len(v) else float("nan")
for name in names:
    try: D = load(name)
    except FileNotFoundError as e: print(f"{name}: まだ無い({Path(e.filename).name})"); continue
    S = [d for d in D if d["mode"] != 0]; U = [d for d in D if d["mode"] == 0]   # S = 対応している型の本
    tk = [d for d in S if d["k"] == d["mode"]]; pt = [d for d in tk if d["pt"]]
    print(f"\n== {name}: 成功 {sum(d['ok'] for d in D)} / {len(D)}(対応している型 {sum(d['ok'] for d in S)} / {len(S)}・未対応 {sum(d['ok'] for d in U)} / {len(U)})")
    print(f"  型が合う {len(tk)} / {len(S)}(什器でないと読んだ {sum(d['k'] == 0 for d in S)}・別の型 {sum(d['k'] not in (0, d['mode']) for d in S)})→ 点が読めた {len(pt)}(掴んで置く側へ落ちた {sum(d['fell'] for d in S)})")
    for lab, P in (("成功", [d for d in pt if d["ok"]]), ("失敗", [d for d in pt if not d["ok"]])):
        if P: print(f"  型も点もある {lab} {len(P)} 本: A の水平の誤差 中央 {md([d['dA'] for d in P]):.1f}cm 最大 {max(d['dA'] for d in P):.1f}(本当のカメラで戻すと 中央 {md([d['dA_true'] for d in P if 'dA_true' in d]):.1f}cm)・高さ 中央 {md([abs(d['dz']) for d in P]):.1f}cm・向き 中央 {md([d['dang'] for d in P]):.0f}° 最大 {max(d['dang'] for d in P):.0f}°・手首 中央 {md([d['dyaw'] for d in P]):.0f}°")
    if rows_on:
        for d in sorted(D, key=lambda d: (d["task"], d["ep"])):
            g = lambda k, f="{:.1f}": f.format(d[k]) if k in d else "—"
            print(f"  {d['task'][2:62]:60s} {d['ep']} 型 {d['mode']}→{d['k']} {'点あり' if d['pt'] else '点なし'} A {g('dA')}cm(本当のカメラ {g('dA_true')})高さ {g('dz')} 向き {g('dang', '{:.0f}')}°(本当のカメラ {g('dang_true', '{:.0f}')})手首 {g('dyaw', '{:.0f}')}° | {'成功' if d['ok'] else ('衝突' if d['col'] else '×')} {d['steps']} | {str(d['vtag'])[:40]}")
print("FXREAD_DONE")
