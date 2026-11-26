#!/usr/bin/env python3
"""物体ごとの「掴める把持姿勢」をシミュレータで直接探す。

## なぜ要るか
把持オフセット表は順方向デモの **運搬中** の相対姿勢の中央値だった。
実測すると、その姿勢を再現しても掴めない（akita_black_bowl は相対姿勢が
一致するのに指間が 0.001 まで閉じ切る＝空掴み）。運搬中の統計には
「どこを・どの向きで掴んだか」が入っていない。

検証がタダ（物体が持ち上がったかを sim で見るだけ）なので、推定をやめて
**総当たりで実際に持ち上がる姿勢を探す**。1 物体あたり 25 通り。

出力: work/grasp_poses.json  {obj_name: {"r","theta","dz","yaw","lift"}}
"""
from __future__ import annotations

import argparse, json, os, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "work"))


def candidates_yaw() -> list[dict]:
    """★★ θ（掴む位置）と yaw（指の向き）を **独立に** 探す。

    従来は `yaw = θ` に固定していた（縁を半径方向に掴む前提）。
    そのため縁掴みの型は必ず 90〜180° の手首回転を要求し、
    分布内に収まる指令（上限0.35＝人手の範囲）では **90°に約143step** かかって
    300step の予算を食い潰していた（把持は直るが設置が壊れる）。

    グリッパは対称なので指の向きは実質 2 通り（0 と π/2）。
    位置と向きを分ければ、同じ把持点に対して回転量の小さい選択肢が出る。
    """
    out = [{"r": 0.0, "theta": 0.0, "dz": dz, "yaw": y}
           for dz in (0.0, 0.02, 0.05, 0.09) for y in (0.0, np.pi / 2)]
    for r in (0.035, 0.055, 0.08, 0.11, 0.13):
        for th in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            for dz in (0.0, 0.02, 0.05, 0.09):
                for y in (0.0, np.pi / 2):
                    out.append({"r": r, "theta": th, "dz": dz, "yaw": y})
    return out


def candidates_full() -> list[dict]:
    """★★ 直交した格子。以前の格子は **半径と高さを独立に振っていなかった**:

        通常格子: r=0.055 は dz∈{0.01,0.03} としか組まない
        高低格子: dz=0.00 は r∈{0,0.03} としか組まない
        → **(大きい r, dz=0)** と **r>0.055** が一度も試されない

    実測でこの穴が全滅 3 物体の正体だった:
        cream_cheese  r=0.055 θ=π   dz=0.00 で +5.6cm（格子の外）
        frying_pan    r=0.10  θ=π   dz=0.01 で +6.8cm（柄。r 上限 0.055 の外）
    どちらも「物理的に掴めない」のではなく探索していないだけだった。
    """
    out = [{"r": 0.0, "theta": 0.0, "dz": dz, "yaw": yaw}
           for dz in (0.0, 0.02, 0.05, 0.09) for yaw in (0.0, np.pi / 2)]
    for r in (0.035, 0.055, 0.08, 0.11, 0.13):
        for th in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            for dz in (0.0, 0.02, 0.05, 0.09):
                out.append({"r": r, "theta": th, "dz": dz, "yaw": th})
    return out


def candidates(tall: bool = False) -> list[dict]:
    """tall=True: 背の高い物体・薄い物体向けに dz を広げる。

    ★ 1 巡目で wine_bottle / cream_cheese / frypan / yellow_book が 25 通り全滅した。
      旧オフセット表の実測 z は wine_bottle 9.1cm・black_book 10.7cm・
      cream_cheese 0.1cm で、1 巡目の dz(1〜5cm) の **外側**にあった。
    """
    if tall:
        out = []
        for dz in (0.0, 0.07, 0.09, 0.11):
            for yaw in (0.0, np.pi / 2):
                out.append({"r": 0.0, "theta": 0.0, "dz": dz, "yaw": yaw})
        for r in (0.03,):
            for th in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
                for dz in (0.0, 0.07, 0.09):
                    out.append({"r": r, "theta": th, "dz": dz, "yaw": th})
        return out
    out = []
    for dz in (0.01, 0.03, 0.05):
        for yaw in (0.0, np.pi / 4, np.pi / 2):
            out.append({"r": 0.0, "theta": 0.0, "dz": dz, "yaw": yaw})
    # 縁を掴む型: 指の開閉軸を半径方向に向ける（yaw = theta）
    for r in (0.035, 0.055):
        for th in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            for dz in (0.01, 0.03):
                out.append({"r": r, "theta": th, "dz": dz, "yaw": th})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_gen"))
    ap.add_argument("--out", default=str(R / "work/grasp_poses.json"))
    ap.add_argument("--objects", default="")
    ap.add_argument("--shard", default="", help="i/n 形式。物体を n 分割して i 番目だけ")
    ap.add_argument("--by-kind", action="store_true",
                    help="★ (物体, 置き場) ごとに探す。同じ物体でも置き場で最適な掴み方が違う"
                         "（実測: ketchup は籠 88%% / トレイ 38%%、chocolate_pudding は"
                         "戸棚 100%% / トレイ 0%%）。容器の中は縁を避ける必要がある")
    ap.add_argument("--tall", action="store_true")
    ap.add_argument("--n-scene", type=int, default=3)
    ap.add_argument("--both", action="store_true", help="通常格子と高低格子の両方")
    ap.add_argument("--full", action="store_true", help="直交した格子（88通り）")
    ap.add_argument("--yaw-free", action="store_true",
                    help="θ と yaw を独立に探す（168通り）。回転量の小さい姿勢を選べる")
    ap.add_argument("--dump", default="", help="全候補の結果をこのJSONに保存する")
    ap.add_argument("--top-k", type=int, default=8,
                    help="1シーン目の上位いくつを残りのシーンで検証するか")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    from libero.libero.envs import OffScreenRenderEnv
    from scripted_pick_place import ScriptedPickPlace, Phase

    # ★★ 物体名 -> **シーンの異なる** BDDL を最大 n_scene 本。
    #   1 本だけで判定すると、たまたま取りにくい配置に当たった物体を
    #   「どの姿勢もだめ」と誤って捨てる（実測: wine_bottle は別シーンでは
    #   同じ姿勢で成功していたのに、1 本判定では 25 通り全滅と出た）。
    per_obj: dict[str, list[Path]] = {}
    seen: dict[str, set] = {}
    for p in sorted(Path(a.bddl_dir).glob("*.bddl")):
        m = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", p.read_text(), re.S)
        if not m: continue
        g = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", m.group(1))
        if not g: continue
        obj = g[0][0]
        if a.by_kind:
            mk = re.match(r"rev_([a-z0-9_]+?)__([a-z0-9_]+?)__", p.stem)
            if mk:
                obj = f"{mk.group(1)}__{mk.group(2)}"
        sc = re.match(r"rev_([A-Z_]+SCENE\d+)", p.stem)
        sc = sc.group(1) if sc else p.stem
        per_obj.setdefault(obj, []); seen.setdefault(obj, set())
        if sc not in seen[obj] and len(per_obj[obj]) < a.n_scene:
            seen[obj].add(sc); per_obj[obj].append(p)
    if a.objects:
        want = set(a.objects.split(","))
        per_obj = {k: v for k, v in per_obj.items() if k in want}
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        keys = sorted(per_obj)[i::n]
        per_obj = {k: per_obj[k] for k in keys}
        print(f"シャード {i}/{n}: {len(per_obj)} 物体")
    print(f"対象 {len(per_obj)} 物体")

    cands = (candidates_yaw() if a.yaw_free else
             candidates_full() if a.full else
             (candidates(True) + candidates(False) if a.both else candidates(a.tall)))
    table = {}
    outp = Path(a.out)
    if outp.exists():
        table = json.loads(outp.read_text())
    for oi, (obj, bps) in enumerate(sorted(per_obj.items()), 1):
        if obj in table:
            print(f"[{oi}] {obj} は既にある → 飛ばす"); continue

        def run(bp, cs):
            """1 シーンで候補群を試し、各候補の上昇量を返す。"""
            try:
                env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=64,
                                         camera_widths=64)
            except Exception as e:
                print(f"    {bp.stem[:40]} 環境作成に失敗 {type(e).__name__}"); return None
            obs = env.reset(); dim = env.robots[0].action_dim
            for _ in range(10): obs, _, _, _ = env.step(np.zeros(dim))
            base = np.asarray(env.sim.get_state().flatten()).copy()
            outv = []
            for gp in cs:
                env.sim.set_state_from_flattened(base); env.sim.forward()
                env.env.timestep = 0; env.env.done = False
                obs, _, _, _ = env.step(np.zeros(dim))
                _o = obj.split("__")[0]
                z0 = float(obs[f"{_o}_pos"][2])
                pol = ScriptedPickPlace(grasp_pose=gp)
                for t in range(200):
                    ee = np.asarray(obs["robot0_eef_pos"])
                    op = np.asarray(obs[f"{_o}_pos"])
                    act = pol.act(ee, op, ee, obs.get("robot0_eef_quat"))
                    obs, _, d, _ = env.step(act)
                    if d or pol.phase in (Phase.MOVE_ABOVE_TARGET, Phase.PLACE,
                                          Phase.RELEASE, Phase.DONE):
                        break
                op = np.asarray(obs[f"{_o}_pos"])
                gq = np.asarray(obs["robot0_gripper_qpos"])
                lift = float(op[2] - z0)
                ok = lift > 0.02 and abs(float(gq[0] - gq[1])) > 0.004
                outv.append(lift if ok else 0.0)
            env.close()
            return outv

        # ★ 2 段探索。全候補を全シーンで回すと 264 通り/物体になる。
        #   1 シーン目で絞り、**上位だけを残りのシーンで検証**すれば 104 通りで済み、
        #   「1 シーンだけの判定を信じない」という要件は満たせる。
        v0 = run(bps[0], cands)
        if v0 is None:
            print(f"[{oi}/{len(per_obj)}] {obj} × シーンを作れない"); continue
        if a.top_k > 0:
            # 1 シーン目で絞る（速いが、絞る判断自体が単一シーン判定になる）
            top = [i for i in sorted(range(len(cands)), key=lambda i: -v0[i])[:a.top_k]
                   if v0[i] > 0]
            if not top:
                print(f"[{oi}/{len(per_obj)}] {obj} × {len(cands)} 通り 1シーン目で全滅")
                outp.write_text(json.dumps(table, indent=1, ensure_ascii=False)); continue
        else:
            # ★ 全探索。1 シーン目で落ちた候補が別シーンでは通ることがあるので
            #   （wine_bottle が実例）、絞らずに全候補を全シーンで測る。
            top = list(range(len(cands)))
        acc = {i: [v0[i]] for i in top}
        for bp in bps[1:]:
            vs = run(bp, [cands[i] for i in top])
            if vs is None: continue
            for k, i in enumerate(top):
                acc[i].append(vs[k])
        if not any(v > 0 for vals in acc.values() for v in vals):
            print(f"[{oi}/{len(per_obj)}] {obj} × {len(cands)} 通り x {len(bps)} シーン 全滅")
            outp.write_text(json.dumps(table, indent=1, ensure_ascii=False)); continue
        if a.dump:
            # ★ 全候補の結果を残す。今日「別の基準で選び直せない」ために
            #   再探索が必要になった。保存しておけば次からは選択だけで済む。
            import os as _os
            _d = {}
            _f = Path(a.dump)
            if _f.exists():
                _d = json.loads(_f.read_text())
            _d[obj] = [{**cands[i], "lifts": acc[i]} for i in acc]
            _f.write_text(json.dumps(_d, ensure_ascii=False))
        best_i = max(acc, key=lambda i: (sum(1 for v in acc[i] if v > 0),
                                         float(np.mean(acc[i]))))
        best = dict(cands[best_i])
        best["scenes_ok"] = int(sum(1 for v in acc[best_i] if v > 0))
        best["n_scene"] = len(acc[best_i])
        best["lift"] = round(float(np.mean(acc[best_i])), 4)
        table[obj] = best
        print(f"[{oi}/{len(per_obj)}] {obj} ○ r={best['r']:.3f} th={best['theta']:.2f} "
              f"dz={best['dz']:.2f} yaw={best['yaw']:.2f} "
              f"{best['scenes_ok']}/{best['n_scene']} シーン 平均={best['lift']:.3f}", flush=True)
        outp.write_text(json.dumps(table, indent=1, ensure_ascii=False))
    print(f"→ {outp}  {len(table)} 物体")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
