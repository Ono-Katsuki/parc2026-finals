#!/usr/bin/env python3
"""逆転タスクの初期状態を、**順方向デモの終了状態**から作る(2026-09-09)。

## なぜ
bddl の `(In X tray_contain_region)` からサンプルすると物体がトレイに食い込み、
物理エンジンが弾き出す。籠・トレイ族は 50 回試して 0 回しか成立しない(実測)。
一方**公式の .pruned_init を注入すると全物体が 0.00mm で完全に安定**する。
→ 運営はサンプルしていない。順方向タスクの**終了状態**を初期状態にしていると推測できる。
   「スープをトレイに入れる」を実行した終わりは、定義上トレイに正しく収まっている。

人手デモ(pool_human: initstate_i と action_i を持つ)を開ループ再生して終了状態を取れば、
同じものが作れる。画像を描かないので 1 デモ数秒。

使い方:
  PYTHONPATH=~/dev/LIBERO-plus MUJOCO_GL=glfw venv/bin/python work/make_init_from_forward.py \
      --tasks A_LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray
"""
from __future__ import annotations
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R)); sys.path.insert(0, str(Path.home() / "dev/PARC2026_final"))
MOVE_TOL = 0.001
FALL_TOL = 0.05


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_pool/train"))
    ap.add_argument("--human", default=str(R / "work/pool_human"))
    ap.add_argument("--fwd-bddl", default=str(Path.home() / "dev/LIBERO-plus/libero/libero/bddl_files"))
    ap.add_argument("--out", default=str(R / "work/t3_pool_init"))
    ap.add_argument("--tasks", default="", help="stem のカンマ区切り。空なら --only-missing")
    ap.add_argument("--only-missing", action="store_true", help="初期状態がまだ無いものだけ")
    ap.add_argument("--inits", type=int, default=20)
    ap.add_argument("--settle", type=int, default=30)
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    from libero.libero.envs import OffScreenRenderEnv

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bd = Path(a.bddl_dir)
    stems = ([s.strip() for s in a.tasks.split(",") if s.strip()] if a.tasks
             else [p.stem for p in sorted(bd.glob("*.bddl"))])
    if a.only_missing:
        stems = [s for s in stems if not (out / f"{s}.pruned_init").exists()]
    # 順方向 bddl を探す(逆転タスク名から機構の接頭辞を外す)
    fwd_map = {p.stem: p for p in Path(a.fwd_bddl).rglob("*.bddl")}
    print(f"{len(stems)} タスク", flush=True)
    summary = {}
    for i, stem in enumerate(stems, 1):
        src = re.sub(r"^[A-E]_", "", stem)
        hn = Path(a.human) / f"{src}.npz"
        fb = fwd_map.get(src)
        if not hn.exists() or fb is None:
            print(f"[{i}] ✗ 素材なし demo={hn.exists()} bddl={fb is not None} {stem[:52]}", flush=True)
            summary[stem] = 0; continue
        d = np.load(hn, allow_pickle=True)
        eps = [k for k in d.files if k.startswith("action_")]
        try:
            envf = OffScreenRenderEnv(bddl_file_name=str(fb), camera_heights=128, camera_widths=128)
            envr = OffScreenRenderEnv(bddl_file_name=str(bd / f"{stem}.bddl"), camera_heights=128, camera_widths=128)
        except Exception as e:
            print(f"[{i}] ✗ env {type(e).__name__} {stem[:48]}", flush=True); summary[stem] = 0; continue
        # 逆転側の goal 物体と obj_of_interest
        text = (bd / f"{stem}.bddl").read_text()
        ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split())
        gm = re.search(r"\(:goal.*?\(On\s+([A-Za-z0-9_]+)", text, re.S)
        tgt = gm.group(1) if gm else ""
        keep = []
        for j, k in enumerate(eps):
            if len(keep) >= a.inits: break
            ist = d.get(f"initstate_{j}")
            if ist is None: continue
            envf.reset(); envf.sim.set_state_from_flattened(np.asarray(ist)); envf.sim.forward()
            acts = np.asarray(d[k], np.float32)
            for t in range(len(acts)):
                envf.step(acts[t])
            st = np.asarray(envf.sim.get_state().flatten(), np.float64).copy()
            # ★ 逆転側の env に注入して成立するか検査(公式と同じ手順)
            try:
                obs = envr.reset(); envr.sim.set_state_from_flattened(st); envr.sim.forward()
            except Exception:
                continue
            dim = envr.robots[0].action_dim
            done = False
            for _ in range(10): obs, _, done, _ = envr.step(np.zeros(dim))
            base = {kk[:-4]: np.asarray(obs[kk]).copy() for kk in obs
                    if kk.endswith("_pos") and not kk.startswith("robot0") and not kk.endswith("_to_robot0_eef_pos")}
            for _ in range(a.settle): obs, _, done, _ = envr.step(np.zeros(dim))
            if done: continue
            bad = False
            for n, p0 in base.items():
                c = obs.get(n + "_pos")
                if c is None: continue
                dd = float(np.sum(np.abs(np.asarray(c) - p0)))
                if n in ooi:
                    if n == tgt and dd > FALL_TOL: bad = True
                elif dd > MOVE_TOL: bad = True
                if bad: break
            if not bad: keep.append(st)
        envf.close(); envr.close()
        summary[stem] = len(keep)
        if keep:
            import torch
            torch.save(np.stack(keep), out / f"{stem}.pruned_init")
        print(f"[{i}/{len(stems)}] {'✓' if keep else '✗'} {stem[:50]:52} {len(keep):2}/{len(eps)}", flush=True)
    got = sum(1 for v in summary.values() if v > 0)
    print(f"\n★ 順方向の終了状態から作れた {got}/{len(summary)} タスク(計 {sum(summary.values())} 本)")
    (out / "FROM_FORWARD.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
