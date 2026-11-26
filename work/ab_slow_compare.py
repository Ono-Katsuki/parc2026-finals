#!/usr/bin/env python3
"""推論時の減速 A/B の集計(2026-09-29)。collect_dpo の npz ディレクトリ 2 つを (タスク, seed) で対応させる。

  identity <基準> <照合>   照合側の全 npz が基準と行動列までビット一致するか。一致で exit 0
  paired   <基準> <新>     成功/衝突/時間切れ・McNemar・タスク別勝敗・カテゴリ別・滑らかさ指標
                            さらに「初手の並進が倍率どおりか」でノブが効いたことを確かめる

成功の定義は採点と同じ success ∧ ¬collided([[parc2026-scoring-formula]])。
"""
import glob
import json
import os
import sys
from math import comb

import numpy as np


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        m = json.loads(str(z["meta"]))
        eps = m["episodes"]
        for i, e in enumerate(eps):
            out[(os.path.basename(f), e["seed"])] = dict(
                e, task=m["task_id"], cat=m.get("category", "?"), max_steps=m.get("max_steps", 300),
                action=z[f"action_{i}"] if f"action_{i}" in z.files else None)
    return out


def kind(e):
    if e["success"] and not e["collided"]:
        return "ok"
    if e["collided"]:
        return "col"
    return "to" if e["steps"] >= e["max_steps"] else "other"


def identity(base_dir, chk_dir):
    b, c = load(base_dir), load(chk_dir)
    if not c:
        print("★ 照合側が空"); return 1
    bad = 0
    for k, e in c.items():
        if k not in b:
            print(f"★ 基準に無い: {k}"); bad += 1; continue
        eb = b[k]
        same = (e["action"] is not None and eb["action"] is not None
                and e["action"].shape == eb["action"].shape and np.array_equal(e["action"], eb["action"]))
        print(f"  {k[0][:60]} seed {k[1]}: 行動列 {'一致' if same else '★不一致'}  "
              f"({kind(eb)} {eb['steps']} → {kind(e)} {e['steps']})")
        bad += not same
    print(f"照合 {len(c)} 本中 不一致 {bad}")
    return 0 if bad == 0 else 1


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(base_dir, new_dir):
    b, n = load(base_dir), load(new_dir)
    keys = sorted(set(b) & set(n))
    print(f"対応 {len(keys)} 本(基準 {len(b)} / 新 {len(n)})")
    if not keys:
        return 1

    def summ(d):
        ks = [kind(d[k]) for k in keys]
        okk = [k for k in keys if kind(d[k]) == "ok"]
        med = lambda f: float(np.median([d[k][f] for k in okk])) if okk else float("nan")
        return dict(ok=ks.count("ok"), col=ks.count("col"), to=ks.count("to"), other=ks.count("other"),
                    jerk=med("jerk"), sparc=med("sparc"), steps=med("steps"), path=med("path_len"))

    sb, sn = summ(b), summ(n)
    print("| | 成功 | 衝突 | 時間切れ | その他 | jerk 中央 | SPARC 中央 | step 中央 | 経路長 中央 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, s in (("基準", sb), ("新", sn)):
        print(f"| {name} | {s['ok']} | {s['col']} | {s['to']} | {s['other']} | {s['jerk']:.0f} | "
              f"{s['sparc']:.2f} | {s['steps']:.0f} | {s['path']:.3f} |")
    print("(jerk/SPARC/step/経路長は各側の成功エピソードの中央値)")

    gain = sum(kind(b[k]) != "ok" and kind(n[k]) == "ok" for k in keys)
    loss = sum(kind(b[k]) == "ok" and kind(n[k]) != "ok" for k in keys)
    print(f"\n不一致対: 新で成功に変わった {gain} / 新で失敗に変わった {loss}  McNemar 両側 p = {mcnemar_p(gain, loss):.4f}")

    # 失敗の種類の遷移(基準→新)
    trans = {}
    for k in keys:
        t = (kind(b[k]), kind(n[k]))
        trans[t] = trans.get(t, 0) + 1
    print("遷移(基準→新): " + ", ".join(f"{a}→{c} {v}" for (a, c), v in sorted(trans.items()) if a != c))

    # タスク別
    tasks = sorted({k[0] for k in keys})
    w = l = t = 0
    for tk in tasks:
        kk = [k for k in keys if k[0] == tk]
        db = sum(kind(b[k]) == "ok" for k in kk); dn = sum(kind(n[k]) == "ok" for k in kk)
        w += dn > db; l += dn < db; t += dn == db
    print(f"タスク別(成功本数): 勝 {w} / 負 {l} / 同 {t}")
    both0 = sum(all(kind(b[k]) != "ok" and kind(n[k]) != "ok" for k in keys if k[0] == tk) for tk in tasks)
    print(f"両側とも全滅のタスク {both0}(差の付かない構造的タスクを含む)")

    # カテゴリ別
    cats = sorted({b[k]["cat"] for k in keys})
    print("\n| カテゴリ | 基準 成功/衝突/時間切れ | 新 成功/衝突/時間切れ |")
    print("|---|---|---|")
    for c in cats:
        kk = [k for k in keys if b[k]["cat"] == c]
        f = lambda d: "/".join(str(sum(kind(d[k]) == x for k in kk)) for x in ("ok", "col", "to"))
        print(f"| {c} | {f(b)} | {f(n)} |")

    # ノブが効いたか: 初手(同じ初期観測→同じチャンク)の並進が倍率どおりか
    r = []
    for k in keys:
        ab, an = b[k]["action"], n[k]["action"]
        if ab is None or an is None:
            continue
        x, y = np.abs(ab[0, :3]), np.abs(an[0, :3])
        m = (x > 1e-3) & (x < 0.9)
        if m.any():
            r.extend((y[m] / x[m]).tolist())
        if not np.array_equal(ab[0, 3:], an[0, 3:]):
            r.append(float("nan"))  # 回転・グリッパは変えていないはず
    if r:
        rr = np.array(r)
        print(f"\n初手の並進比 |新|/|基準|: 中央 {np.nanmedian(rr):.4f}  範囲 {np.nanmin(rr):.4f}〜{np.nanmax(rr):.4f}"
              f"  回転/グリッパ不一致 {int(np.isnan(rr).sum())} 本")
    return 0


if __name__ == "__main__":
    mode, a, c = sys.argv[1:4]
    sys.exit(identity(a, c) if mode == "identity" else paired(a, c))
