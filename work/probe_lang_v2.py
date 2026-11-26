#!/usr/bin/env python3
"""同じ画に「別の物体を指す指示」を投げて行動が変わるかを測る(2026-09-09、v2)。

## v1 の欠陥
A と E を対比したが、この 2 つは**最初の局面が同一**(同じ物体を掴みに行き、置き先だけ違う)。
最初の 8 step が似ているのは正しい挙動で、言語無視の証拠にならなかった。

## v2
同じ観測に対して
  (1) 本来の指示            "take the black bowl off the plate and put it back on the table"
  (2) 場面内の**別の物体**  "take the ketchup off the plate and put it back on the table"
  (3) 対照(=(1)をもう一度)  決定性の確認
を投げる。(1)-(2) が (1)-(3) と同程度なら、**言語で対象を選んでいない**。

さらに「どこへ向かうか」を直接見るため、各指示で 20 step 開ループ実行し、
EE が **どの物体に近づいたか**を測る。行動の L2 より解釈しやすい。
"""
from __future__ import annotations
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
FIN = Path(os.environ.get("PARC_FIN", str(Path.home() / "dev/PARC2026_final")))
sys.path.insert(0, str(R)); sys.path.insert(0, str(FIN))
sys.path.insert(0, str(R / "work"))
LANG = re.compile(r"\(:language\s+(.*?)\)\s*\n", re.S)
OBJS = re.compile(r"\(:objects(.*?)\n\s*\)\s*\n", re.S)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_pool/train"))
    ap.add_argument("--init-dir", default=str(R / "work/t3_pool_init"))
    ap.add_argument("--server-url", default="http://127.0.0.1:8014")
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--roll", type=int, default=20, help="各指示で開ループ実行する step 数")
    ap.add_argument("--out", default=str(R / "work/logs/lang_probe_v2.json"))
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    from gen_t3_bench import article
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    from libero.libero.envs import OffScreenRenderEnv
    from pipeline.remote_policy import RemotePolicyClient as RemotePolicy
    import torch

    bd, idir = Path(a.bddl_dir), Path(a.init_dir)
    cand = [p for p in sorted(bd.glob("A_*.bddl")) if (idir / f"{p.stem}.pruned_init").exists()]
    pol = RemotePolicy(server_url=a.server_url, timeout_sec=180)
    rows = []
    for i, bp in enumerate(cand[:a.tasks], 1):
        text = bp.read_text()
        lang = " ".join(LANG.search(text).group(1).split())
        m = re.match(r"take (the .+?) (off the top of|out of|off|from under|from) (the .+?) and", lang)
        if not m:
            continue
        tgt_phrase, prep, holder_phrase = m.groups()
        # 場面内の別の物体(掴める大きさのもの)を選ぶ
        objs = []
        for line in OBJS.search(text).group(1).splitlines():
            if "-" not in line: continue
            for n in line.split("-")[0].split():
                objs.append(n.strip())
        gm = re.search(r"\(:goal.*?\(On\s+([A-Za-z0-9_]+)", text, re.S)
        tgt = gm.group(1)
        others = [o for o in objs if o != tgt and article(o) != tgt_phrase
                  and not any(k in o.lower() for k in ("cabinet", "shelf", "table", "stove", "microwave", "rack"))]
        if not others:
            continue
        alt = article(others[0])
        lang_alt = lang.replace(tgt_phrase, alt, 1)

        inits = torch.load(idir / f"{bp.stem}.pruned_init", weights_only=False)
        env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=128, camera_widths=128)
        obs0 = env.reset()
        env.sim.set_state_from_flattened(np.asarray(inits[0])); env.sim.forward()
        dim = env.robots[0].action_dim
        for _ in range(10):
            obs0, _, _, _ = env.step(np.zeros(dim))
        state0 = np.asarray(env.sim.get_state().flatten(), np.float64).copy()
        pos = {o: np.asarray(obs0.get(f"{o}_pos", np.full(3, np.nan))) for o in objs}

        def roll(instr):
            env.sim.set_state_from_flattened(state0); env.sim.forward()
            o = env._get_observations() if hasattr(env, "_get_observations") else obs0
            pol.reset(instruction=instr, seed=42)
            acts, ee = [], []
            for _ in range(a.roll):
                act = np.asarray(pol.get_action(o), np.float64)
                acts.append(act)
                o, _, _, _ = env.step(act)
                ee.append(np.asarray(o["robot0_eef_pos"], np.float64).copy())
            return np.stack(acts), np.stack(ee)

        A1, E1 = roll(lang)
        A2, E2 = roll(lang_alt)
        A3, E3 = roll(lang)
        env.close()

        def d(x, y): return float(np.linalg.norm(x - y))
        def nearest(ee):
            last = ee[-1]
            cand_ = {o: float(np.linalg.norm(last - p)) for o, p in pos.items() if not np.isnan(p).any()}
            return min(cand_, key=cand_.get), min(cand_.values())
        n1, d1 = nearest(E1); n2, d2 = nearest(E2)
        rows.append({"task": bp.stem, "lang": lang, "lang_alt": lang_alt,
                     "d_diff": d(A1, A2), "d_same": d(A1, A3), "norm": float(np.linalg.norm(A1)),
                     "ee_move_diff": d(E1, E2), "near_real": n1, "near_alt": n2,
                     "dist_real": d1, "dist_alt": d2, "target": tgt})
        print(f"[{i}] {bp.stem[:40]:42}\n     本来 → {lang[:74]}\n     別物 → {lang_alt[:74]}\n"
              f"     行動差 別物 {d(A1,A2):7.3f} / 同一 {d(A1,A3):.5f} / 行動の大きさ {np.linalg.norm(A1):.3f}"
              f" | EE 到達先 本来={n1[:22]}({d1:.3f}) 別物={n2[:22]}({d2:.3f})", flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    if rows:
        import statistics as st
        print(f"\n★ 別の物体を指した時の行動差 L2 中央 {st.median([r['d_diff'] for r in rows]):.3f}")
        print(f"  同じ指示を2回     L2 中央 {st.median([r['d_same'] for r in rows]):.5f}")
        print(f"  行動そのものの大きさ 中央 {st.median([r['norm'] for r in rows]):.3f}")
        print(f"  EE の20step後の位置の差 中央 {st.median([r['ee_move_diff'] for r in rows]):.4f} m")
        ch = sum(1 for r in rows if r["near_real"] != r["near_alt"])
        print(f"  指示で最終的に近い物体が変わった: {ch}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
