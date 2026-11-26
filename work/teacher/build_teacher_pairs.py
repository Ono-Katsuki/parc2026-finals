#!/usr/bin/env python
"""★ 10/04 先生の成功から DPO の組を作る(最近傍の対は 82% が同じ行動で材料にならなかった → R1 の失敗した状態そのもので 先生 ≻ R1)。
  l(負け・観測) = [R1 のプール, R1 のファイル, ep, t0]   … 観測と R1 の行動のチャンク(学習側 train_oft_sft.py がそのまま読む)
  w(勝ち)       = ["pool_teacher_dpo", <先生のファイル>, 0, t0] … action_0 = R1 の先頭(acts[:t0]) + 先生の続き。学習側は action_0[t0:t0+8] を読む
点検(組ごと): 先頭が R1 の記録と一致 / 先生のチャンクの |z|<=3 / 並進の向きの差(cos)と速さの比を記録し、--cos-max・--speed-min で絞る。
  ./venv/bin/python work/teacher/build_teacher_pairs.py work/teacher/full_* --out-pairs work/dpo_pairs/teacher_pairs.json --out-pool work/pool_teacher_dpo
"""
import argparse, glob, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
POOLS = ["pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_deep"]
ST = json.load(open(R / "work/f5rep27000_srv/model_weights/policy/dataset_statistics.json"))
CH = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out-pairs", default=str(R / "work/dpo_pairs/teacher_pairs.json"))
    ap.add_argument("--out-pool", default=str(R / "work/pool_teacher_dpo"))
    ap.add_argument("--cos-max", type=float, default=0.9, help="並進の向きがこれより揃っている組は落とす(同じ行動 = 情報なし)")
    ap.add_argument("--speed-min", type=float, default=0.5, help="先生のチャンクの速さが R1 のこの倍未満なら落とす(「止まれ」を教えない)")
    a = ap.parse_args()
    pool = Path(a.out_pool); pool.mkdir(parents=True, exist_ok=True)
    for q in pool.glob("*.npz"):   # 作り直すときは前の版を残さない(組の json と 1 対 1)
        q.unlink()
    pairs, why, cosv, spd = [], Counter(), [], []
    for d in a.dirs:
        for f in sorted(glob.glob(f"{d}/*.npz")):
            if "/FAIL_" in f:
                continue
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
            # ★ pool_mac_t12 と _rb に同じ名前で中身の違うファイルがある。meta の pool(10/04 以降)を優先し、無ければ先頭が一致するプールを選ぶ
            t0 = int(m["t0"]); pa = np.asarray(z["prefix_action"], np.float32); ta = np.asarray(z["teacher_action"], np.float32)
            cands = [m["pool"]] if m.get("pool") else [p for p in POOLS if (R / "work" / p / m["file"]).exists()]
            src = d0 = ra = None
            for p in cands:
                if not (R / "work" / p / m["file"]).exists():
                    continue
                d_ = np.load(R / "work" / p / m["file"], allow_pickle=True); ra_ = np.asarray(d_[f"action_{m['ep']}"], np.float32)
                if len(pa) == t0 and len(ra_) >= t0 and np.allclose(pa, ra_[:t0], atol=1e-6):
                    src, d0, ra = p, d_, ra_; break
            if src is None:
                why["先頭が一致する R1 の記録が無い"] += 1; continue
            sm = json.loads(str(d0["meta"]))
            if len(ta) < CH or len(ra) < t0 + CH:
                why["短い"] += 1; continue
            w, l = ta[:CH], ra[t0:t0 + CH]
            s = ST.get("libero_object" if m.get("family") == "object" else "libero_spatial")["action"]
            zz = np.abs((w[:, :6] - np.array(s["mean"][:6])) / np.array(s["std"][:6]))
            if zz.max() > 3:
                why["|z|>3"] += 1; continue
            mw, ml = w[:, :3].mean(0), l[:, :3].mean(0)
            cos = float(mw @ ml / (np.linalg.norm(mw) * np.linalg.norm(ml) + 1e-9))
            sp = float(np.linalg.norm(w[:, :3], axis=1).mean() / max(np.linalg.norm(l[:, :3], axis=1).mean(), 1e-6))
            cosv.append(cos); spd.append(sp)
            if cos > a.cos_max:
                why[f"向きが同じ(cos>{a.cos_max})"] += 1; continue
            if sp < a.speed_min:
                why[f"遅い(<{a.speed_min}倍)"] += 1; continue
            name = f"{Path(d).name}__{Path(f).stem}.npz"   # ★ 同じ名前の R1 ファイルが別プールにある → 走行の名前を付けて一意に(上書きで良い側が入れ替わった)
            meta = {"task_id": m["task_id"], "instruction": sm.get("instruction", ""), "category": m.get("category"), "src": [src, m["file"], m["ep"]],
                    "t0": t0, "teacher": m.get("chosen"), "episodes": [{"success": True, "steps": int(t0 + len(ta)), "teacher_from": t0}]}
            np.savez_compressed(pool / name, meta=json.dumps(meta), action_0=np.concatenate([pa, ta]).astype(np.float32))
            pairs.append({"task": m["task_id"], "cat": m.get("category"), "r1": m.get("r1"), "cos": round(cos, 3), "speed": round(sp, 3),
                          "off": (m.get("chosen") or {}).get("off"), "l": [src, m["file"], int(m["ep"]), t0], "w": ["pool_teacher_dpo", name, 0, t0]})
    Path(a.out_pairs).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_pairs).write_text(json.dumps(pairs, ensure_ascii=False))
    q = lambda v: [round(float(x), 2) for x in np.percentile(v, [10, 50, 90])] if v else None
    print(f"組 {len(pairs)}(落とした: {dict(why)})")
    print(f"  向きの cos p10/50/90 {q(cosv)}  速さの比 p10/50/90 {q(spd)}")
    print(f"  カテゴリ {dict(Counter(p['cat'] for p in pairs))}")
    print(f"  タスク(基)の数 {len({p['task'].split('_view')[0].split('_add')[0] for p in pairs})}、最大の使い回し {max(Counter(p['l'][1] for p in pairs).values()) if pairs else 0}")
    print(f"→ {a.out_pairs} / {pool}")


if __name__ == "__main__":
    main()
