#!/usr/bin/env python3
"""探索の全候補結果から、**回転量が最小** の把持姿勢を選ぶ。

## なぜ選び直すか
従来の選択は「多くのシーンで持ち上がる」だけで、**必要な手首回転を考慮していなかった**。
その結果、縁掴みの型は 90〜180° の回転を要求し:

    回転を速く出す（指令1.0）→ 正規化後 12.8σ。損失を独占して学習不能
    回転を遅く出す（上限0.35）→ 90°に約143step。300step予算の半分を消費し
                              設置相が足りず成功率が落ちる（実測 42%→19%）

グリッパは対称なので **yaw と yaw+π は同じ把持**。実効回転角は
`|((yaw - yaw0 + π/2) mod π) - π/2|` で最大 90°。これを最小化する候補を選ぶ。

## 選択の順序
1. 全シーンで持ち上がる候補に絞る（無ければ 1 シーンでも可）
2. **実効回転角が小さい順**
3. 同点なら持ち上げ量が大きい順
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path

R = Path(__file__).resolve().parent.parent


def eff_rot(yaw: float, yaw0: float = 0.0) -> float:
    """対称性を考慮した実効回転角（0〜π/2）。"""
    d = (yaw - yaw0 + math.pi / 2) % math.pi - math.pi / 2
    return abs(d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", default="work/gpy_dump", help="接頭辞。0〜5 を読む")
    ap.add_argument("--out", default="work/grasp_poses_yaw.json")
    ap.add_argument("--max-rot", type=float, default=math.pi / 2,
                    help="この実効回転角を超える候補は捨てる")
    a = ap.parse_args()

    dump = {}
    for i in range(8):
        f = Path(f"{a.dumps}{i}.json")
        if f.exists():
            dump.update(json.loads(f.read_text()))
    print(f"候補データ {len(dump)} 型")

    table, stats = {}, {"回転ゼロ": 0, "回転あり": 0, "全滅": 0}
    for kind, cands in sorted(dump.items()):
        ok = [c for c in cands if sum(1 for v in c["lifts"] if v > 0) == len(c["lifts"])]
        if not ok:
            ok = [c for c in cands if any(v > 0 for v in c["lifts"])]
        ok = [c for c in ok if eff_rot(c["yaw"]) <= a.max_rot + 1e-6]
        if not ok:
            stats["全滅"] += 1
            continue
        ok.sort(key=lambda c: (round(eff_rot(c["yaw"]), 3),
                               -sum(1 for v in c["lifts"] if v > 0),
                               -sum(c["lifts"]) / max(len(c["lifts"]), 1)))
        b = dict(ok[0])
        b["scenes_ok"] = sum(1 for v in b["lifts"] if v > 0)
        b["n_scene"] = len(b["lifts"])
        b["lift"] = round(sum(b["lifts"]) / max(len(b["lifts"]), 1), 4)
        b["eff_rot"] = round(eff_rot(b["yaw"]), 3)
        b.pop("lifts", None)
        table[kind] = b
        stats["回転ゼロ" if b["eff_rot"] < 0.05 else "回転あり"] += 1

    Path(a.out).write_text(json.dumps(table, indent=1, ensure_ascii=False))
    print(f"→ {a.out}  {len(table)} 型")
    print(f"  {stats}")
    rots = sorted(v["eff_rot"] for v in table.values())
    if rots:
        print(f"  実効回転角: 中央値 {rots[len(rots)//2]:.3f} rad / 最大 {rots[-1]:.3f} rad")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
