#!/usr/bin/env python3
"""同じ観測に指示だけ変えて投げ、行動が変わるかを測る(2026-09-09)。

## なぜ
未知の逆転タスクでの失敗は 55〜88% が「物体に近づかない」。指示の言い換えでは
EE 最短が 0.279→0.277 と**まったく動かなかった**。仮説は 2 つある:
  (a) 完了状態に見えるので動かない(視覚 prior が支配)
  (b) そもそも言語条件付けがほぼ効いていない
(b) なら **rollout 不要**で判定できる。同じ画に別の指示を投げて行動が同じなら、
言語を見ていない。

A と E は同じ順方向タスクから作られ **init が完全一致**で goal だけが違う。
  A: take the black bowl off the plate and put it back on the table ...
  E: take the black bowl off the plate and put it on the cabinet
同じ観測・違う指示の対がタダで手に入る。

## 出力
1 対ごとに、最初のチャンク(8 step)の行動の L2 差と、並進方向のなす角。
対照として **同じ指示を 2 回**投げた差(=決定性の確認、0 のはず)も出す。
"""
from __future__ import annotations
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
FIN = Path(os.environ.get("PARC_FIN", str(Path.home() / "dev/PARC2026_final")))
sys.path.insert(0, str(R)); sys.path.insert(0, str(FIN))
LANG = re.compile(r"\(:language\s+(.*?)\)\s*\n", re.S)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_pool/train"))
    ap.add_argument("--init-dir", default=str(R / "work/t3_pool_init"))
    ap.add_argument("--server-url", default="http://127.0.0.1:8014")
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--out", default=str(R / "work/logs/lang_probe.json"))
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    from libero.libero.envs import OffScreenRenderEnv
    from pipeline.remote_policy import RemotePolicyClient as RemotePolicy
    import torch

    bd = Path(a.bddl_dir)
    # init が一致する A/E の対を作る
    SEC = re.compile(r"\(:init(.*?)\n\s*\)\s*\n", re.S)
    bysrc = {}
    for p in sorted(bd.glob("*.bddl")):
        mech, src = p.stem.split("_", 1)
        if mech not in ("A", "E"):
            continue
        t = p.read_text()
        bysrc.setdefault(src, {})[mech] = (p, " ".join(SEC.search(t).group(1).split()),
                                           " ".join(LANG.search(t).group(1).split()))
    pairs = [(s, d["A"], d["E"]) for s, d in bysrc.items()
             if "A" in d and "E" in d and d["A"][1] == d["E"][1]
             and (Path(a.init_dir) / f"{d['A'][0].stem}.pruned_init").exists()]
    print(f"init 一致の A/E 対 {len(pairs)} 組(初期状態があるもの)", flush=True)
    pairs = pairs[:a.pairs]
    pol = RemotePolicy(server_url=a.server_url, timeout_sec=180)
    rows = []
    for i, (src, (pa, _, la), (pe, _, le)) in enumerate(pairs, 1):
        inits = torch.load(Path(a.init_dir) / f"{pa.stem}.pruned_init", weights_only=False)
        env = OffScreenRenderEnv(bddl_file_name=str(pa), camera_heights=128, camera_widths=128)
        obs = env.reset()
        env.sim.set_state_from_flattened(np.asarray(inits[0])); env.sim.forward()
        dim = env.robots[0].action_dim
        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros(dim))
        def chunk(instr, seed=42):
            pol.reset(instruction=instr, seed=seed)
            return np.stack([np.asarray(pol.get_action(obs), np.float64) for _ in range(a.chunk)])
        ca, ce, ca2 = chunk(la), chunk(le), chunk(la)
        env.close()
        def cmp(x, y):
            d = float(np.linalg.norm(x - y))
            u, v = x[:, :3].ravel(), y[:, :3].ravel()
            cos = float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9))
            return d, cos
        d_ae, cos_ae = cmp(ca, ce)
        d_aa, cos_aa = cmp(ca, ca2)
        rows.append({"src": src, "d_AE": d_ae, "cos_AE": cos_ae, "d_AA": d_aa,
                     "norm_A": float(np.linalg.norm(ca)), "lang_A": la, "lang_E": le})
        print(f"[{i}/{len(pairs)}] {src[:44]:46} 指示違い L2={d_ae:7.4f} cos={cos_ae:+.3f} | 同一指示 L2={d_aa:.5f}", flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    if rows:
        import statistics as st
        print(f"\n★ 指示を変えたときの行動差 L2 中央 {st.median([r['d_AE'] for r in rows]):.4f}"
              f" / 並進のcos 中央 {st.median([r['cos_AE'] for r in rows]):+.3f}")
        print(f"  同じ指示を2回(決定性の確認) L2 中央 {st.median([r['d_AA'] for r in rows]):.6f}")
        print(f"  行動そのものの大きさ L2 中央 {st.median([r['norm_A'] for r in rows]):.4f}")
        print("\n  → 指示違いの L2 が同一指示とほぼ同じ = 言語を見ていない")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
