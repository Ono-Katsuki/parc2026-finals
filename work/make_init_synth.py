"""逆転タスクの初期状態を「公式と同じ分布」で合成する(2026-09-10)。

公式配布 pruned_init(4 タスク × 50)の測定: 対象物は直立(upz 0〜4°)、xy は bddl 領域幅の散らばり、
red mug は yaw 全周乱数。env.reset() のサンプル(缶が横倒し・マグ 15〜29° 傾き)とも、順方向終了状態
(本が平置き・マグ平均 7° 傾き)とも一致しない。→ 順方向終了状態を土台(他物体の配置はそのまま)に、
対象物だけ「直立・yaw 乱数・xy ノイズ・少し上から落として静定」で置き直し、検証して保存する。

検証(公式の注入手順と同じ): reset → 注入 → ゼロ行動 10 step(基準)→ 40 step。対象物の傾き < 5°、
基準からの移動 < 3mm、非対象物 < 1mm、done が立たない。

使い方:
  PYTHONPATH=~/dev/LIBERO-plus MUJOCO_GL=glfw venv/bin/python work/make_init_synth.py --tasks A_... --n 50
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R)); sys.path.insert(0, str(Path.home() / "dev/PARC2026_final"))

# ★ 09/11: 箱型(butter/pudding/cheese/milk)を全周 yaw にすると指の開き軸と面が合わず no_grasp になる
#   (合成 init の pudding/butter が採取 0)。箱と本は ±20° に抑える。缶・マグ・丼・瓶は全周。
# 公式 two mugs の porcelain/white_yellow は yaw 固定(sd 0)、red mug は全周。名前の一致は YAW_SMALL を先に見る
YAW_FULL = ("mug", "soup", "sauce", "ketchup", "juice", "bowl", "pot", "bottle", "dressing", "salad")
YAW_SMALL = ("book", "butter", "pudding", "cheese", "milk", "porcelain", "white_yellow")


def quat_mul(q, r):  # wxyz
    w1, x1, y1, z1 = q; w2, x2, y2, z2 = r
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def upz_deg(q):  # 物体 z 軸と世界 z の角度
    w, x, y, z = q
    zz = 1 - 2 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(zz, -1, 1))))


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def bottom_z(sim, body_name: str) -> float:
    """物体ボディに属する geom の最下点(近似: 中心 z − 最大半径)。姿勢を変えたときの接地高さ合わせに使う。"""
    try:
        bid = sim.model.body_name2id(body_name)
    except Exception:
        return float("nan")
    zs = []
    for g in range(sim.model.ngeom):
        if sim.model.geom_bodyid[g] == bid:
            zs.append(float(sim.data.geom_xpos[g][2]) - float(np.max(sim.model.geom_size[g])))
    return min(zs) if zs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_pool/train"))
    ap.add_argument("--base-dir", default=str(R / "work/t3_pool_init50"), help="土台の init(順方向終了状態)")
    ap.add_argument("--base-fallback", default=str(R / "work/t3_pool_init"))
    ap.add_argument("--human", default=str(R / "work/pool_human"), help="直立の基準姿勢(順方向 initstate_0)")
    ap.add_argument("--out", default=str(R / "work/t3_pool_init_synth"))
    ap.add_argument("--tasks", default="")
    ap.add_argument("--only-missing", action="store_true")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--tries", type=int, default=250)
    ap.add_argument("--xy-noise", type=float, default=0.02, help="土台の対象物位置からの一様ノイズ半幅[m]")
    ap.add_argument("--drop", type=float, default=0.01, help="置き直しの高さ[m](上から落として静定)")
    ap.add_argument("--settle", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--append", action="store_true", help="既存の pruned_init に連結する(2 巡目の補充)")
    # ★ 10/19 R3 の合成の組み合わせ(gen_t3_combo.py)用。どちらも既定は従来どおり
    ap.add_argument("--force-holder-anchor", action="store_true",
                    help="対象物を必ず init 述語の置き場(物体)の位置に置き直す(土台は順方向の初期状態 = 物は元の場所にある)")
    ap.add_argument("--avoid-init-dir", default="",
                    help="この dir の同名 pruned_init(物差しの init)と同じ土台は使わない。対象物以外の物の位置が 3mm 以内で一致する土台を外す")
    ap.add_argument("--place-from-bench", action="store_true",
                    help="bddl-dir の BENCH.json の combo.place(物 → 置き場)で init 述語の置き場を上書きする(同じ容器に 2 つ)")
    ap.add_argument("--spread", type=float, default=0.0,
                    help="同じ置き場に 2 つ以上置くとき、置き場の錨を y 方向にこの間隔でずらす[m](0 = ずらさない)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    from libero.libero.envs import OffScreenRenderEnv
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bd = Path(a.bddl_dir)
    stems = ([s.strip() for s in a.tasks.split(",") if s.strip()] if a.tasks
             else [p.stem for p in sorted(bd.glob("*.bddl"))])
    if a.only_missing:
        stems = [s for s in stems if not (out / f"{s}.pruned_init").exists()]
    import torch
    print(f"{len(stems)} タスク", flush=True)
    for i, stem in enumerate(stems, 1):
        text = (bd / f"{stem}.bddl").read_text()
        goals = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+[A-Za-z0-9_]+\)", re.search(r"\(:goal(.*?)\n\s*\)", text, re.S).group(1))
        tgts = list(dict.fromkeys(goals))
        ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split())
        src = re.sub(r"^[A-E]_", "", stem)
        # ★ 置き場の種類でノイズを変える: caddy の仕切り(本が立つ溝)は xy 0.5cm・yaw ±5°、皿/丼の上は 1cm
        init_preds = re.findall(r"\((On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\)", re.search(r"\(:init(.*?)\n\s*\)", text, re.S).group(1))
        holder_of = {o: h for _, o, h in init_preds}
        if a.place_from_bench and (bd / "BENCH.json").exists():
            holder_of.update(json.loads((bd / "BENCH.json").read_text()).get(stem, {}).get("combo", {}).get("place") or {})
        def noise_for(t):
            h = holder_of.get(t, "")
            if "caddy" in h: return 0.005, 0.09
            if "plate" in h or "bowl" in h or "stove" in h: return 0.010, None
            return a.xy_noise, None
        basef = Path(a.base_dir) / f"{stem}.pruned_init"
        if not basef.exists(): basef = Path(a.base_fallback) / f"{stem}.pruned_init"
        borrowed = False
        if not basef.exists():
            # ★ 同じシーン(同じ物体集合=同じ qpos 配列)の別タスクの init を土台に借りる。対象物は置き場の
            #   物体位置を錨にして置き直すので、借用元で対象物がどこにあっても構わない。
            scene = re.match(r"^[A-E]_([A-Z_]+SCENE\d+)_", stem)
            cands = []
            if scene:
                for d_ in (Path(a.base_dir), Path(a.base_fallback)):
                    cands += sorted(d_.glob(f"?_{scene.group(1)}_*.pruned_init"))
            if cands:
                basef = cands[0]; borrowed = True
        hn = Path(a.human) / f"{src}.npz"
        if not hn.exists():
            # 直立姿勢の参照も同シーンの人手デモから借りる
            scene = re.match(r"^[A-E]_([A-Z_]+SCENE\d+)_", stem)
            hs = sorted(Path(a.human).glob(f"{scene.group(1)}_*.npz")) if scene else []
            if hs: hn = hs[0]
        if not hn.exists():
            print(f"[{i}] ✗ 素材なし(人手デモ) {stem[:52]}", flush=True); continue
        if basef.exists():
            bases = np.asarray(torch.load(basef, weights_only=False))
        else:
            # ★ 同シーンの土台も無い(STUDY_SCENE3 等)→ 逆転 bddl の env.reset()(bddl サンプル)を土台にする。
            #   対象物は置き場の物体位置に置き直すので、サンプラが対象物を変な所に置いても構わない。
            try:
                env0 = OffScreenRenderEnv(bddl_file_name=str(bd / f"{stem}.bddl"), camera_heights=128, camera_widths=128)
                bl = []
                for _ in range(10):
                    env0.reset()
                    for _ in range(10): env0.step(np.zeros(env0.robots[0].action_dim))
                    bl.append(np.asarray(env0.sim.get_state().flatten(), np.float64).copy())
                env0.close(); bases = np.stack(bl); borrowed = True
                print(f"[{i}] 土台: bddl サンプル {len(bases)} 本 {stem[:48]}", flush=True)
            except Exception as e:
                print(f"[{i}] ✗ 土台なし {type(e).__name__} {stem[:48]}", flush=True); continue
        d = np.load(hn, allow_pickle=True)
        try:
            env = OffScreenRenderEnv(bddl_file_name=str(bd / f"{stem}.bddl"), camera_heights=128, camera_widths=128)
        except Exception as e:
            print(f"[{i}] ✗ env {type(e).__name__} {stem[:48]}", flush=True); continue
        dim = env.robots[0].action_dim
        env.reset(); sim = env.sim  # ★ reset のたびに MjSim が作り直されるので都度取り直す
        # 直立の基準姿勢: 順方向 initstate_0(物体は机上で直立)から取る
        addr = {}
        for t in tgts:
            try:
                addr[t] = sim.model.get_joint_qpos_addr(f"{t}_joint0")
            except Exception:
                addr[t] = None
        ist0 = np.asarray(d["initstate_0"])
        sim.set_state_from_flattened(ist0); sim.forward()
        upq = {}
        for t in tgts:
            if addr[t] is None: continue
            s0, s1 = addr[t]
            q = np.asarray(sim.data.qpos[s0 + 3:s0 + 7]).copy()
            upq[t] = q if upz_deg(q) < 10 else np.array([1, 0, 0, 0.0])
        # ★ 土台の対象物位置は人手の置き癖・落下(本が棚から落ちた等)を含む。xy クラスタの中央値から
        #   6cm 以内の土台だけ使い、z は中央値に揃える(平置きの本も立位の高さから落として直立させる)。
        anch = {}
        def holder_body(t):
            h = holder_of.get(t, "")
            for suf in ("_contain_region", "_top_side", "_top_region", "_region", "_side"):
                if h.endswith(suf): h = h[: -len(suf)]; break
            return h
        env.reset(); sim = env.sim; sim.set_state_from_flattened(np.asarray(bases[0], np.float64)); sim.forward()
        for t in tgts:
            if addr[t] is None: continue
            s0, _ = addr[t]
            P = np.array([[b[1 + s0], b[1 + s0 + 1], b[1 + s0 + 2]] for b in bases])
            med = np.median(P, axis=0)
            okb = np.linalg.norm(P[:, :2] - med[:2], axis=1) < 0.06
            hb = holder_body(t)
            try:
                hpos = np.asarray(sim.data.body_xpos[sim.model.body_name2id(f"{hb}_main")]).copy()
            except Exception:
                hpos = None
            # 借用土台、または土台の対象物が置き場から 12cm 以上離れている(置き場に無い)なら、置き場の物体位置を錨に
            if hpos is not None and (borrowed or a.force_holder_anchor or np.linalg.norm(med[:2] - hpos[:2]) > 0.12):
                med = np.array([hpos[0], hpos[1], hpos[2] + 0.06]); okb = np.ones(len(bases), bool)
            anch[t] = (med, okb)
        if a.spread > 0:
            # 同じ置き場の錨を持つ対象物どうしを y 方向に並べる(籠・トレイに 2 つ入れる組み合わせ)
            groups = {}
            for t, (med, okb) in anch.items():
                groups.setdefault((round(float(med[0]), 3), round(float(med[1]), 3)), []).append(t)
            for ts in groups.values():
                if len(ts) > 1:
                    for j, t in enumerate(ts):
                        med, okb = anch[t]
                        anch[t] = (med + np.array([0.0, (j - (len(ts) - 1) / 2) * a.spread, 0.0]), okb)
        # ★ 土台の姿勢が一貫して非直立(ワインラックの瓶=横倒し等)なら、直立化せず土台の姿勢を保つ
        keep_pose = {}
        for t in tgts:
            if addr[t] is None: continue
            s0, _ = addr[t]
            U = [upz_deg(b[1 + s0 + 3:1 + s0 + 7]) for b in bases]
            keep_pose[t] = float(np.median(U)) > 20.0
        good = np.ones(len(bases), bool)
        for t, (med, okb) in anch.items(): good &= okb
        n_avoid = 0
        if a.avoid_init_dir and (Path(a.avoid_init_dir) / f"{stem}.pruned_init").exists():
            # ★ 10/19 土台は試行の順に bases[tr % n] を使うので、種を変えても物差しと学習が同じ土台(対象物以外が同じ配置)を
            #   共有していた。物差しの init に使われた土台を、対象物以外の自由関節の位置で特定して外す
            ruler = np.asarray(torch.load(Path(a.avoid_init_dir) / f"{stem}.pruned_init", weights_only=False))
            m_ = sim.model
            tgt_adr = {addr[t][0] for t in tgts if addr[t] is not None}
            free = [m_.jnt_qposadr[j] for j in range(m_.njnt) if m_.jnt_type[j] == 0 and m_.jnt_qposadr[j] not in tgt_adr]
            idx = np.concatenate([np.arange(1 + q, 1 + q + 3) for q in free]) if free else np.zeros(0, int)
            if len(idx):
                for bi in range(len(bases)):
                    if good[bi] and float(np.min(np.max(np.abs(ruler[:, idx] - np.asarray(bases[bi])[idx]), axis=1))) < 0.003:
                        good[bi] = False; n_avoid += 1
        base_idx = np.where(good)[0]
        if len(base_idx) == 0: base_idx = np.arange(len(bases))
        keep = []; stats = {"tilt": 0, "moved": 0, "other": 0, "done": 0, "fell": 0}
        for tr in range(a.tries):
            if len(keep) >= a.n: break
            st = np.asarray(bases[base_idx[tr % len(base_idx)]], np.float64).copy()
            env.reset(); sim = env.sim; sim.set_state_from_flattened(st); sim.forward()
            ok_set = True
            anchor = {}
            for t in tgts:
                if addr[t] is None: ok_set = False; break
                s0, s1 = addr[t]
                p = np.asarray(sim.data.qpos[s0:s0 + 3]).copy()
                p[2] = anch[t][0][2]  # z は土台クラスタの中央値(立位の高さ)に揃える
                if a.force_holder_anchor:
                    # ★ 10/19 従来は xy を土台の対象物の位置から取り、錨は z だけ使っていた。合成の組み合わせは土台が
                    #   順方向の初期状態(物は元の場所)なので、xy も置き場の錨(+ spread)に置く。
                    #   z は「置き場の中心 + 6cm」だとケチャップの底が皿の上面より下に入り込んで弾かれ倒れた(実測)→
                    #   机に置かれているときの中心の高さ + 1.5cm(皿の上面・トレイ/籠の床は机から 1〜2cm)から落とす
                    p[2] = float(sim.data.qpos[s0 + 2]) + 0.015
                    p[:2] = anch[t][0][:2]
                anchor[t] = p
                if keep_pose.get(t):
                    q = np.asarray(sim.data.qpos[s0 + 3:s0 + 7]).copy()
                    newp = np.asarray(sim.data.qpos[s0:s0 + 3]).copy() + np.array([0, 0, 0.003])
                    if a.force_holder_anchor:   # 横倒しの物(KS5 のケチャップ等)も置き場の上へ(姿勢は保つ)
                        newp = p + np.array([0, 0, 0.003])
                else:
                    xyn, yawcap = noise_for(t)
                    # ★ 土台が平置き(本)でも立位で接地するよう、姿勢変更前後の最下点の差で z を補正する
                    b0 = bottom_z(sim, f"{t}_main")
                    if yawcap is not None: yaw = rng.uniform(-yawcap, yawcap)
                    elif any(k in t for k in YAW_SMALL): yaw = rng.uniform(-0.35, 0.35)
                    else: yaw = (rng.uniform(-np.pi, np.pi) if any(k in t for k in YAW_FULL) else rng.uniform(-0.35, 0.35))
                    qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
                    q = quat_mul(qz, upq[t])
                    newp = p + np.array([rng.uniform(-xyn, xyn), rng.uniform(-xyn, xyn), a.drop])
                    if b0 == b0:  # 姿勢だけ先に入れて最下点を測り、土台の接地高さに合わせる
                        sim.data.qpos[s0 + 3:s0 + 7] = q; sim.forward()
                        b1 = bottom_z(sim, f"{t}_main")
                        if b1 == b1:
                            newp[2] += (b0 - b1)
                sim.data.qpos[s0:s0 + 3] = newp; sim.data.qpos[s0 + 3:s0 + 7] = q
                sim.data.qvel[sim.model.get_joint_qvel_addr(f"{t}_joint0")[0]:sim.model.get_joint_qvel_addr(f"{t}_joint0")[1]] = 0
            if not ok_set: break
            sim.forward()
            done = False
            for _ in range(a.settle): obs, _, done, _ = env.step(np.zeros(dim))
            if done: stats["done"] += 1; continue
            st2 = np.asarray(sim.get_state().flatten(), np.float64).copy()
            # 検証: 公式手順(reset → 注入 → 10 step 基準 → 40 step)
            env.reset(); sim = env.sim; sim.set_state_from_flattened(st2); sim.forward()
            for _ in range(10): obs, _, done, _ = env.step(np.zeros(dim))
            base = {kk[:-4]: np.asarray(obs[kk]).copy() for kk in obs
                    if kk.endswith("_pos") and not kk.startswith("robot0") and not kk.endswith("_to_robot0_eef_pos")}
            for _ in range(40): obs, _, done, _ = env.step(np.zeros(dim))
            if done: stats["done"] += 1; continue
            bad = None
            for n, p0 in base.items():
                c = obs.get(n + "_pos")
                if c is None: continue
                dd = float(np.linalg.norm(np.asarray(c) - p0))
                if n in tgts:
                    if dd > 0.003: bad = "moved"; break
                elif n not in ooi and dd > 0.001: bad = "other"; break
            if bad is None:
                for t in tgts:
                    s0, s1 = addr[t]
                    q = np.asarray(sim.data.qpos[s0 + 3:s0 + 7]); p = np.asarray(sim.data.qpos[s0:s0 + 3])
                    if not keep_pose.get(t) and upz_deg(q) > 5: bad = "tilt"; break
                    # ★ z は土台と比べない(土台自体が浮いている場合がある: D 本は棚の 10cm 上にあった)。
                    #   落下は「検証 40 step で 3mm 以上動かない」で弾ける。ここは横ずれだけ見る。
                    if np.linalg.norm(p[:2] - anchor[t][:2]) > noise_for(t)[0] + 0.03: bad = "fell"; break
            if bad: stats[bad] += 1; continue
            keep.append(np.asarray(sim.get_state().flatten(), np.float64).copy())
        env.close()
        if keep:
            arr = np.stack(keep)
            if a.append and (out / f"{stem}.pruned_init").exists():
                prev = np.asarray(torch.load(out / f"{stem}.pruned_init", weights_only=False))
                arr = np.concatenate([prev, arr], 0)[: max(a.n, len(prev))] if len(prev) < a.n else prev
            torch.save(arr, out / f"{stem}.pruned_init")
        print(f"[{i}/{len(stems)}] {'✓' if keep else '✗'} {stem[:50]:52} {len(keep):2}/{a.n} (試行 {tr+1}, 却下 {stats}"
              + (f", 物差しと同じ土台を除外 {n_avoid}" if a.avoid_init_dir else "") + ")", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
