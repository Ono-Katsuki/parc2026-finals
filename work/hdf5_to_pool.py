#!/usr/bin/env python3
"""LIBERO の**人手デモ**(hdf5)を、reverse_harvest が読めるプール形式へ変換する。

## なぜ
T3の反転デモが作れなかった原因は、順方向デモが無かったこと(監査2026-09-01)。
`pool_pi05` の T3化できる素タスクは16種・置き場3種で、**公式T3が使う tray / shelf は0本**。
一方 `yifengzhu-hf/LIBERO-datasets` の **libero_90** には必要な70タスクが各50デモ揃っている。

## 方策ロールアウトより良い理由
1. **成功率100%**(ロールアウトは6〜7割。実測で5分/タスクかかる)
2. **接近区間が最初から入っている**(反転デモに接近が無いのが構造的欠陥だった)
3. **ベースと同じ行動分布**(手続き的デモは yaw 12.9σ で学習を潰した前科がある)
さらに **libero_90 は OFT の学習データに入っていない**(公式は spatial/object/goal/10 のみ)
＝モデルにとって本当に新しい情報。

## 出力
`action_{i}` と `initstate_{i}`(そのデモ自身の初期状態)を書く。**人手デモは自分の初期状態から
しか再現しない**(開ループ再生なので、別の init から流すと再現しない)。実測: 自分の init から
なら 6/6 で done=True。画像は reverse_harvest が再生時に録り直すので保存しない。
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path.home() / "dev/libero_demos/libero_90"))
    ap.add_argument("--suite", default="libero_90")
    ap.add_argument("--out", default=str(R / "work/pool_human"))
    ap.add_argument("--per-task", type=int, default=20, help="1タスクあたりの上限デモ数")
    a = ap.parse_args()
    import h5py

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.src).glob("*.hdf5"))
    print(f"hdf5 {len(files)} 本 → {out}")
    n_ep_all = 0
    for fi, f in enumerate(files, 1):
        tid = f.stem[:-5] if f.stem.endswith("_demo") else f.stem
        dst = out / f"{tid[:100]}.npz"
        if dst.exists():
            print(f"[{fi}/{len(files)}] 既にあり {tid[:56]}"); continue
        with h5py.File(f, "r") as h:
            d = h["data"]
            try:
                lang = json.loads(str(d.attrs["problem_info"]))["language_instruction"]
            except Exception:
                lang = tid.replace("_", " ")
            keys = sorted((k for k in d.keys() if k.startswith("demo_")),
                          key=lambda x: int(x.split("_")[1]))
            # ★ 先頭から採ると1種類に偏る罠を3回踏んでいる。等間隔で採る。
            if a.per_task and len(keys) > a.per_task:
                step = len(keys) / a.per_task
                keys = [keys[int(i * step)] for i in range(a.per_task)]
            pay, eps = {}, []
            for i, k in enumerate(keys):
                g = d[k]
                pay[f"action_{i}"] = np.asarray(g["actions"], np.float32)
                pay[f"initstate_{i}"] = np.asarray(g.attrs["init_state"], np.float64)
                eps.append({"seed": i, "success": True, "collided": False,
                            "steps": int(len(g["actions"])), "src": k})
            np.savez_compressed(
                dst, meta=json.dumps({"task_id": tid, "suite": a.suite,
                                      "category": "Human Demo", "instruction": lang,
                                      "round": 1, "seed0": 0, "episodes": eps}), **pay)
        n_ep_all += len(eps)
        print(f"[{fi}/{len(files)}] {tid[:56]:56s} {len(eps):3d}本 "
              f"{dst.stat().st_size/1e6:.1f}MB", flush=True)
    print(f"\n完了: {n_ep_all} エピソード")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
