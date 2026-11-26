#!/usr/bin/env python3
"""10/30 先生の穴埋め → 学習用の通しの手本(records/2026-10-30/r3x.md の 2)。

先生 v1 を --prefix-img で回した出力(<out>/*.npz: prefix_action・prefix_state_sim・prefix_front/wrist + teacher_*)を、
引き継ぐ前(平均化 OFT の記録の再生)と先生の区間をつないだ 1 本にして、collect_dpo と同じ形で書く:
  meta(元の dgte_i0 の meta を引き継ぎ、episodes を成功 1 本に)・action_0・state_0・front_0・wrist_0(長さ付き JPEG の連結)
出力名は dgte と同じ <task_id>_<8 桁>.npz。init 0・seed 42(採点と同じ条件)の手本だけを通す。
★ 11/01 同じ失敗に back 違いの成功が複数あるとき(--backs 15,35,70)は、back が最小 = 引き継ぎ t0 が最大のもの 1 本だけを書く
  (DAgger: 方策自身の前半を最も長く残し、先生は失敗の直前から直す。旧版は出力名が同じで最後に書いた back 70・t0=0 が残っていた)。
usage: r3_build_fill.py <先生の出力 dir> <元の dgte_i0 dir> <出力 dir>
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def frames(buf):
    """長さ付き JPEG の連結 → 枚数"""
    b = bytes(np.asarray(buf, np.uint8)); n = i = 0
    while i < len(b):
        i += 4 + int.from_bytes(b[i:i + 4], "little"); n += 1
    assert i == len(b), "JPEG の連結が壊れている"
    return n


def jerk(a):
    aj = np.asarray(a, np.float64)[:, :6]
    return float(np.sqrt((np.diff(aj, n=3, axis=0) ** 2).mean()) / 0.05 ** 3) if len(aj) >= 4 else float("nan")


def main() -> int:
    src_dir, dg_dir, out_dir = (Path(x) for x in sys.argv[1:4])
    out_dir.mkdir(parents=True, exist_ok=True)
    srcs = {f.name: f for f in dg_dir.glob("*.npz")}
    n_ok = 0; skip = Counter(); cats = Counter(); js = []
    best = {}   # 元の記録 → (back, 先生の出力)。back が最小の成功を選ぶ
    for f in sorted(src_dir.glob("*.npz")):
        r = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        if not r.get("teacher_ok"):
            continue
        try:
            b = float(r.get("back"))
        except (TypeError, ValueError):   # --kin の印など数でない back は後回し
            b = 1e9
        if r["file"] not in best or b < best[r["file"]][0]:
            best[r["file"]] = (b, f)
    chosen = {f for _, f in best.values()}
    for f in sorted(src_dir.glob("*.npz")):
        if f not in chosen:
            skip["成功でない・同じ失敗のより大きい back"] += 1; continue
        z = np.load(f, allow_pickle=True)
        r = json.loads(str(z["meta"]))
        if not r.get("teacher_ok") or "prefix_front" not in z.files:
            skip["成功でない・前の画像なし"] += 1; continue
        src = srcs.get(r["file"])
        if src is None:
            skip["元の記録が無い"] += 1; continue
        m = json.loads(str(np.load(src, allow_pickle=True)["meta"]))
        if int(m.get("init_off") or 0) != 0 or int(m["seed0"]) != 42 or int(r["ep"]) != 0:
            skip["採点の条件でない"] += 1; continue
        pa, ta = np.asarray(z["prefix_action"], np.float32), np.asarray(z["teacher_action"], np.float32)
        ps, ts = np.asarray(z["prefix_state_sim"], np.float32), np.asarray(z["teacher_state"], np.float32)
        if len(pa) == 0:
            ps = np.zeros((0, ts.shape[1]), np.float32)
        act = np.concatenate([pa[:, :7], ta[:, :7]]); st = np.concatenate([ps, ts])
        fr = np.concatenate([np.asarray(z["prefix_front"], np.uint8), np.asarray(z["teacher_front"], np.uint8)])
        wr = np.concatenate([np.asarray(z["prefix_wrist"], np.uint8), np.asarray(z["teacher_wrist"], np.uint8)])
        T = len(act)
        if not (len(st) == T == frames(fr) == frames(wr)) or T > 300:
            skip[f"長さが合わない・300 超"] += 1; continue
        jk = jerk(act); js.append(jk)
        m["episodes"] = [{"seed": 42, "success": True, "collided": False, "steps": T, "jerk": jk, "sparc": None,
                          "path": float(np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1).sum())}]
        m["maker"] = {"kind": "teacher_v1_handoff", "src": r["file"], "t0": int(r["t0"]), "back": r["back"], "teacher_steps": len(ta),
                      "phases": r.get("phases"), "src_model": m.get("model_id")}
        h = hashlib.sha1(r["file"].encode()).hexdigest()[:8]
        name = f"{m['task_id'][:110]}_{h}.npz"
        np.savez_compressed(out_dir / name, meta=json.dumps(m, ensure_ascii=False), action_0=act, state_0=st, front_0=fr, wrist_0=wr)
        n_ok += 1; cats[m.get("category")] += 1
    print(f"通しの手本 {n_ok} 本 → {out_dir}")
    print("  カテゴリ:", dict(cats))
    print("  飛ばした:", dict(skip))
    if js:
        print(f"  jerk 中央 {np.median(js):.0f}(25〜75% {np.percentile(js, 25):.0f}〜{np.percentile(js, 75):.0f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
