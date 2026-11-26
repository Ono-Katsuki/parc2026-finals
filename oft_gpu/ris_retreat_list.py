#!/usr/bin/env python
"""★ 10/04 RIS の成功例のうち「まっすぐ戻らない」本を列挙して make_mix --exclude-eps に渡す。
(ユーザーの指示→ 後退する 1 割だけ抜き、掴み直しは残す)

正常経路 = 同じ基タスクの、配置が変わらない変種(照明・背景・ノイズ・カメラ・言葉)の成功例(RIS もキックも無し)の
手先の点群(最初に閉じるまで)と、その経路上の進み具合(t / 閉じる step)。R1 自身・π 自身の Mac 収集から作る。
抜く本(どちらか):
  標準姿勢へ戻る: 始点が標準の開始位置から 2.5cm 超離れていて、最初の 50 step のうちに 1.5cm 以内へ戻る
  後退: 最初に閉じる前に、8 step で進み具合が 0.05 以上戻る区間がある
work/vision_check/ris_direct.py の分類と同じ(10/04 実測: π 教師 10%・π 自身 13%・R1 自身 13%・人手の RIS 再生 67% が該当)。

  python oft_gpu/ris_retreat_list.py --data <R2_DATA> --sources pool_pi05,pool_mac_t12,... --out ris_retreat_excl.json
エピソード番号は make_mix と同じ「meta の episodes の並び順」(action_<i> / state_<i>)。
"""
from __future__ import annotations
import argparse, glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rp_pick_tasks import base_of  # noqa: E402

SAME = {"Background Textures", "Light Conditions", "Sensor Noise", "Camera Viewpoints", "Language Instructions"}
MANI_SRC = ["pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_pi", "pool_mac_t12_pi_rb"]


def fold(b):
    return re.sub(r"_moved$", "", b)


def episodes(pool: Path):
    for f in sorted(pool.glob("*.npz")):
        try:
            z = np.load(f, allow_pickle=True)
            m = json.loads(str(z["meta"].item() if z["meta"].shape == () else z["meta"]))
        except Exception:
            continue
        for i, e in enumerate(m.get("episodes", [])):
            if f"state_{i}" not in z.files or f"action_{i}" not in z.files:
                continue
            st = np.asarray(z[f"state_{i}"], np.float32)
            if st.ndim != 2 or st.shape[1] < 9 or len(st) < 20:
                continue
            yield f, i, m, e, st, np.asarray(z[f"action_{i}"], np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="プールの親ディレクトリ(R2_DATA)")
    ap.add_argument("--sources", required=True, help="調べる RIS の出どころ(カンマ区切り)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from scipy.spatial import cKDTree
    data = Path(a.data)
    start, pts, prog = defaultdict(list), defaultdict(list), defaultdict(list)
    for src in MANI_SRC:
        if not (data / src).is_dir():
            print(f"  (正常経路の材料 {src} が無い)", flush=True)
            continue
        for f, i, m, e, st, act in episodes(data / src):
            if m.get("category") not in SAME or (e.get("ris") or 0) or e.get("kick_steps") or not e.get("success"):
                continue
            b = fold(base_of(m["task_id"]))
            g = np.nonzero(act[:, 6] > 0)[0]
            tc = int(g[0]) if len(g) else len(st)
            start[b].append(st[0, :3]); pts[b].append(st[:tc, :3]); prog[b].append(np.arange(tc) / max(tc, 1))
    s0 = {b: np.median(v, 0) for b, v in start.items()}
    trees = {b: (cKDTree(np.concatenate(pts[b])), np.concatenate(prog[b])) for b in pts if sum(len(x) for x in pts[b]) > 50}
    print(f"正常経路: 基タスク {len(trees)}", flush=True)
    out, stat = [], defaultdict(lambda: [0, 0, 0, 0])   # 本数, 標準へ戻る, 後退, 判定不能
    for src in [s.strip() for s in a.sources.split(",") if s.strip()]:
        if not (data / src).is_dir():
            print(f"  ({src} が無い → 飛ばす)", flush=True)
            continue
        for f, i, m, e, st, act in episodes(data / src):
            if m.get("category") != "Robot Initial States" or not e.get("success"):
                continue
            b = fold(base_of(m["task_id"]))
            g = np.nonzero(act[:, 6] > 0)[0]
            tc = int(g[0]) if len(g) else len(st)
            stat[src][0] += 1
            if b not in s0 or b not in trees or tc < 15:
                stat[src][3] += 1
                continue
            ee = st[:tc, :3]
            d0 = float(np.linalg.norm(ee[0] - s0[b])) * 100
            back = d0 > 2.5 and float((np.linalg.norm(ee[: min(50, tc)] - s0[b], axis=1) * 100).min()) < 1.5
            tree, pg = trees[b]
            _, ii = tree.query(ee)
            p = pg[ii]
            retreat = any(p[t + 8] - p[t] < -0.05 for t in range(0, tc - 8, 2))
            if back or retreat:
                out.append([src, f.name, i])
                stat[src][1] += int(back); stat[src][2] += int(retreat)
    for src, (n, bk, rt, un) in stat.items():
        nx = sum(1 for s_, _, _ in out if s_ == src)
        print(f"  {src:<22} RIS 成功 {n:5d}: 抜く {nx:4d}({100*nx/max(n,1):.0f}%、標準姿勢へ戻る {bk}・後退 {rt})、判定不能(正常経路なし等) {un}", flush=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"=== {len(out)} 本 → {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
