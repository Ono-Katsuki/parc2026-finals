#!/usr/bin/env python3
"""生成した T3 ベンチが**測定器として成立するか**を、方策を使わずに検査する。

落とすべきもの:
  1. env が作れない / goal 領域の site が無い     … 実装ミス
  2. reset 直後から done が立つ                   … 課題になっていない
  3. 何もしないのに対象外の物体が 1mm 超動く      … 公式の衝突定義で**必ず失敗**する
     (LIVING_ROOM_SCENE2 の落下と同じ型。[[parc2026-collision-is-inside-success]])
  4. 対象物が holder から落ちる                   … init のサンプルが成立していない

使い方:
  PYTHONPATH=~/dev/LIBERO-plus MUJOCO_GL=glfw venv/bin/python work/validate_t3_bench.py \
      --dir work/t3_bench --resets 3
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
FIN = Path.home() / "dev/PARC2026_final"
sys.path.insert(0, str(R)); sys.path.insert(0, str(FIN))

SETTLE = 30          # 公式は 10 step。落下を見るため長めに踏む
MOVE_TOL = 0.001     # 公式の衝突判定と同じ 1mm(L1)
FALL_TOL = 0.05      # 対象物が 5cm 動いたら init が成立していない


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(R / "work/t3_bench"))
    ap.add_argument("--resets", type=int, default=3)
    a = ap.parse_args()
    import os; os.environ.setdefault("MUJOCO_GL", "glfw")
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    from libero.libero.envs import OffScreenRenderEnv

    d = Path(a.dir)
    meta = json.loads((d / "BENCH.json").read_text())
    rej = d / "rejected"; rej.mkdir(exist_ok=True)
    rows = []
    for i, bp in enumerate(sorted(d.glob("*.bddl")), 1):
        text = bp.read_text()
        m = meta.get(bp.stem, {})
        gm = re.search(r"\(:goal.*?\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", text, re.S)
        obj, region = (gm.group(1), gm.group(2)) if gm else ("", "")
        ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split())
        rec = {"task": bp.stem, "mech": m.get("mechanism", "?"), "obj": obj,
               "region": region, "ok": False, "why": ""}
        try:
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=128, camera_widths=128)
        except Exception as e:
            rec["why"] = f"env作成失敗 {type(e).__name__}: {str(e)[:60]}"
            rows.append(rec); print(f"[{i}] ✗ {rec['why']} {bp.stem[:40]}", flush=True); continue
        worst_move, fell, done0, no_site = 0.0, False, False, False
        for rs in range(a.resets):
            obs = env.reset()
            dim = env.robots[0].action_dim
            # ★ 公式は reset のあと zero を 10 step 踏んでから測り始める(rollout.py:171-180)。
            #   基準をその前に取ると、置き直しの沈み込みを衝突と誤判定する。
            done = False
            for _ in range(10):
                obs, _, done, _ = env.step(np.zeros(dim))
            base = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                    if k.endswith("_pos") and not k.startswith("robot0")
                    and not k.endswith("_to_robot0_eef_pos")}
            for _ in range(SETTLE):
                obs, _, done, _ = env.step(np.zeros(dim))
            done0 |= bool(done)
            if region.endswith(("_region", "_side", "_top")):
                try:
                    env.sim.data.get_site_xpos(region)
                except Exception:
                    no_site = True
            for n, p0 in base.items():
                c = obs.get(n + "_pos")
                if c is None: continue
                dd = float(np.sum(np.abs(np.asarray(c) - p0)))
                if n in ooi:
                    if n == obj and dd > FALL_TOL: fell = True
                else:
                    worst_move = max(worst_move, dd)
        env.close()
        rec.update(static_move=round(worst_move, 4), done_at_reset=done0,
                   fell=fell, no_site=no_site)
        if no_site:            rec["why"] = f"goal 領域 {region} の site が無い"
        elif done0:            rec["why"] = "reset 直後に done"
        elif fell:             rec["why"] = "対象物が落ちる"
        elif worst_move > MOVE_TOL: rec["why"] = f"静止時に他物体が {worst_move*1000:.1f}mm 動く"
        else:                  rec["ok"] = True
        rows.append(rec)
        print(f"[{i}] {'✓' if rec['ok'] else '✗'} {rec['mech'][0]} {bp.stem[:44]:46} "
              f"移動 {worst_move*1000:5.2f}mm {rec['why']}", flush=True)

    ok = [r for r in rows if r["ok"]]
    for r in rows:
        if not r["ok"]:
            (d / f"{r['task']}.bddl").rename(rej / f"{r['task']}.bddl")
        meta.setdefault(r["task"], {}).update({k: r.get(k) for k in ("ok", "why", "static_move")})
    (d / "BENCH.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (d / "VALIDATE.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    from collections import Counter
    print(f"\n★ 使える {len(ok)}/{len(rows)}")
    print("  機構別:", dict(Counter(r["mech"] for r in ok)))
    print("  落とした理由:", dict(Counter(r["why"].split(" ")[0] for r in rows if not r["ok"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
