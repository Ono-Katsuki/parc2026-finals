#!/usr/bin/env python
"""★ 10/28 R3 T3 格子の課題(work/gen_t3_grid.py → work/t3_grid)の初期状態を作る。

make_init_synth.py を使わない理由: 借りた土台(同じ場面の別課題の init)では対象物 X の xy を置き場へ動かさず z だけ合わせる。
--force-holder-anchor は xy を置き場へ動かすが z は机の高さ + 1.5cm なので、棚の上・引き出しの中・caddy の仕切りには置けない。
格子の from は引き出し・棚・電子レンジ・caddy・重ねた丼が大半なので、置くのは LIBERO 自身に任せる:
  1) env.seed(試行ごと) → reset: LIBERO の bddl サンプラが init 述語 (On/In X from) どおりに置く(引き出し/電子レンジは init の Open で開く)
  2) 10 step 静止 → X を直立のまま yaw だけ回す(公式 init の測定: 直立 + yaw 乱数。make_init_synth と同じ幅)→ 3mm 上から落として 40 step
  3) 検証(make_init_synth と同じ公式の注入手順): reset → 注入 → 10 step(基準)→ 40 step。X の移動 < 3mm・傾き < 5°・対象外の物 < 1mm・done が立たない
     + LIBERO の述語で「X が from にある」かつ goal は未達
出力は make_init_synth と同じ形(<課題>.pruned_init = torch.save した状態の配列)。teacher_x.py --init-dir で読む。

  PYTHONPATH=~/dev/LIBERO-plus MUJOCO_GL=glfw venv/bin/python work/make_init_grid.py --tasks-file list.txt --out work/t3_grid_init --n 3
"""
from __future__ import annotations
import argparse, hashlib, json, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work")); sys.path.insert(0, str(R / "work/teacher")); sys.path.insert(0, str(Path.home() / "dev/PARC2026_final"))
import make_init_synth as MIS  # noqa: E402  quat_mul / upz_deg / YAW_FULL / YAW_SMALL(重い import は main の中だけ)


def yaw_range(x: str, holder: str) -> float:
    if "caddy" in holder:
        return 0.09                      # 仕切りの溝(make_init_synth の noise_for と同じ)
    if any(k in x for k in MIS.YAW_SMALL):
        return 0.35
    if any(k in x for k in MIS.YAW_FULL):
        return float(np.pi)
    return 0.35


def x_geoms(sim, x: str) -> set:
    root = sim.model.jnt_bodyid[sim.model.joint_name2id(f"{x}_joint0")]
    return {g for g in range(sim.model.ngeom) if sim.model.body_rootid[sim.model.geom_bodyid[g]] == root}


def penetrating(sim, xg: set, tol: float = 0.001) -> bool:
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        if ((c.geom1 in xg) != (c.geom2 in xg)) and c.dist < -tol:
            return True
    return False


def place_scan(env, x: str, frm: str, s0: int, rng) -> bool:
    """★ 10/28 20:20 LIBERO の In 配置器は背の高い物を天井に食い込ませて置く(電子レンジのマグ: 区画の中心 +6cm → 天井に刺さって止まる)。
    区画の xy(中心 → だめなら半幅の 4 割以内を 4 か所)で、サンプラが置いた高さから 2mm ずつ下げる: 食い込みが解ける → 次に食い込む(床)手前 + 2mm に置く。
    下げ切っても解けなければ(入らない物)諦める。"""
    sim = env.sim
    sid = sim.model.site_name2id(frm)
    sp = sim.data.site_xpos[sid].copy(); sm = sim.data.site_xmat[sid].reshape(3, 3); hs = sim.model.site_size[sid]
    xg = x_geoms(sim, x)
    q = sim.data.qpos[s0 + 3:s0 + 7].copy(); z_start = float(sim.data.qpos[s0 + 2])
    va = sim.model.get_joint_qvel_addr(f"{x}_joint0")
    # xy は区画の中心 → だめなら中心から半幅の 4 割以内を 4 か所(壁に当たる物は中心寄りでしか入らない)
    for t in range(5):
        u = (0.0, 0.0) if t == 0 else (rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4))
        off = sm @ np.array([u[0] * hs[0], u[1] * hs[1], 0.0])
        free_seen, last_free = False, None
        for k in range(int((z_start - (sp[2] - hs[2] - 0.03)) / 0.002) + 1):
            z = z_start - 0.002 * k
            sim.data.qpos[s0:s0 + 3] = [sp[0] + off[0], sp[1] + off[1], z]
            sim.data.qpos[s0 + 3:s0 + 7] = q
            sim.data.qvel[va[0]:va[1]] = 0
            sim.forward()
            if not penetrating(sim, xg):
                free_seen, last_free = True, z
            elif free_seen:
                break
        if last_free is not None:
            break
    if last_free is None:
        return False
    sim.data.qpos[s0:s0 + 3] = [sp[0] + off[0], sp[1] + off[1], last_free + 0.002]
    sim.data.qpos[s0 + 3:s0 + 7] = q
    sim.data.qvel[va[0]:va[1]] = 0
    sim.forward()
    return True


COMP = re.compile(r"^(desk_caddy_\d+)_(back|front|left|right)_contain_region$")
SCENE_OF = re.compile(r"^[ADE]_((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_")


def borrow_poses(stem: str, x: str, frm: str):
    """★ 10/28 21:00 caddy の仕切りの本: 寝た本は仕切りに入らず、配置器も place_scan も置けない。
    同じ場面の人手デモ「本を <同じ仕切り> に入れる」(LIBERO-90/10)の終わりの状態から、caddy の座標で見た本の姿勢を読む。
    ★ caddy には自由関節が無い(位置は reset ごとに配置器が body_pos で決める)→ qpos は写せない。相対姿勢を、格子の課題の reset 後の
    caddy の姿勢に掛けて本の qpos だけ書く(ロボットはホームのまま = 公式 T3 の init と同じ)。返り値は [(caddy 名, 相対位置, 相対 quat)]"""
    m = COMP.match(frm); sm = SCENE_OF.match(stem)
    if not m or not sm or "book" not in x:
        return []
    import teacher_x as TX
    from libero.libero.envs import OffScreenRenderEnv
    from tv1_common import pred_status
    lp = Path.home() / "dev/LIBERO-plus/libero/libero/bddl_files"
    # 同じ場面 → 無ければ他の STUDY 場面の同じ仕切り(caddy は全場面で同じ型なので caddy 座標の姿勢は写せる。
    # STUDY1 の奥は LIBERO-10 で、hphase に終わりの状態が無い)
    scenes = [sm.group(1)] + [f"STUDY_SCENE{k}" for k in range(1, 5) if f"STUDY_SCENE{k}" != sm.group(1)]
    for sc in scenes:
        src = f"{sc}_pick_up_the_book_and_place_it_in_the_{m.group(2)}_compartment_of_the_caddy"
        bddl = next((lp / d / f"{src}.bddl" for d in ("libero_90", "libero_10") if (lp / d / f"{src}.bddl").exists()), None)
        if bddl is None or TX.hp_file(src) is None:
            continue
        ends = TX.end_states(src)
        if not ends:
            continue
        g = TX.load_h(src, TX.hp_file(src))[0]["goal"][0]          # ['in', 本の名前, 仕切り]
        book, comp = g[1], g[2]; cname = COMP.match(comp).group(1)
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=64, camera_widths=64)
        env.reset(); out = []
        for st in ends:
            try:
                env.sim.set_state_from_flattened(np.asarray(st, np.float64)); env.sim.forward()
                if not all(pred_status(env, [("in", book, comp)])):
                    continue
                sim = env.sim; cb = sim.model.body_name2id(f"{cname}_main")
                a0, a1 = sim.model.get_joint_qpos_addr(f"{book}_joint0"); qb = sim.data.qpos[a0:a1].copy()
                Rc = sim.data.body_xmat[cb].reshape(3, 3).copy(); qc = sim.data.body_xquat[cb].copy()
                out.append((m.group(1), Rc.T @ (qb[:3] - sim.data.body_xpos[cb]), MIS.quat_mul(qc * np.array([1, -1, -1, -1]), qb[3:7]), src))
            except Exception:
                continue
        env.close()
        if out:
            return out
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_grid"))
    ap.add_argument("--tasks", default="", help="課題名のカンマ区切り")
    ap.add_argument("--tasks-file", default="", help="課題名を 1 行 1 つ('#' 行は無視)")
    ap.add_argument("--out", default=str(R / "work/t3_grid_init"))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--tries", type=int, default=30)
    ap.add_argument("--n-file", default="", help="課題ごとの本数(TSV: 課題・本数[・試行の上限]、'#' 行は無視)。無い課題は --n / --tries")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-missing", action="store_true")
    ap.add_argument("--settle", type=int, default=40)
    ap.add_argument("--scan", action="store_true", help="普通に置いて from が外れ、from が什器の区画(site)なら、place_scan で高さを探して置き直す(電子レンジの中/棚の段)")
    ap.add_argument("--debug", action="store_true", help="却下の段と X の位置を試行ごとに出す")
    ap.add_argument("--borrow", action="store_true", help="caddy の仕切りの本は、人手デモの終わりの本と caddy の姿勢を写す(普通・scan で置けないとき)")
    a = ap.parse_args()
    from libero.libero.envs import OffScreenRenderEnv
    from tv1_common import goal_states, pred_status
    import torch
    bd = Path(a.bddl_dir); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bench = json.loads((bd / "BENCH.json").read_text())
    stems = [s.strip() for s in a.tasks.split(",") if s.strip()]
    if a.tasks_file:
        stems += [ln.strip() for ln in open(a.tasks_file) if ln.strip() and not ln.startswith("#")]
    if not stems:
        stems = sorted(bench)
    if a.only_missing:
        stems = [s for s in stems if not (out / f"{s}.pruned_init").exists()]
    # ★ 11/01 PASS=7: 当たり率の低い課題ほど init を多く(--n-file)。試行の上限は既定で本数の 2 倍以上
    nmap = {}
    if a.n_file:
        for ln in open(a.n_file):
            c = ln.rstrip("\n").split("\t")
            if ln.strip() and not ln.startswith("#"):
                n_ = int(c[1]); nmap[c[0].strip()] = (n_, int(c[2]) if len(c) > 2 and c[2].strip() else max(a.tries, 2 * n_))
    print(f"{len(stems)} 課題 → {out}(1 課題 {a.n} 本、試行上限 {a.tries}{'、課題ごとの本数 ' + str(len(nmap)) if nmap else ''})", flush=True)
    t0 = time.time(); n_ok = 0
    for i, stem in enumerate(stems, 1):
        g = bench[stem]["grid"]; x, frm, fk = g["object"], g["from_name"], g["from_kind"].lower()
        text = (bd / f"{stem}.bddl").read_text()
        ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split())
        h = int(hashlib.md5(stem.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(a.seed * 1_000_003 + h)
        try:
            env = OffScreenRenderEnv(bddl_file_name=str(bd / f"{stem}.bddl"), camera_heights=128, camera_widths=128)
        except Exception as e:
            print(f"[{i}/{len(stems)}] ✗ env {type(e).__name__} {str(e)[:80]} {stem}", flush=True); continue
        dim = env.robots[0].action_dim
        keep, stats = [], {"reset": 0, "from": 0, "goal": 0, "tilt": 0, "moved": 0, "other": 0, "done": 0}
        def attempt(sd: int, use_scan: bool, borrow=None):
            """1 試行(種 sd)。成功なら (状態, None)、却下なら (None, 理由)。use_scan: reset 直後に place_scan で置き直す。
            borrow: (caddy 名, 相対位置, 相対 quat)= 人手デモの終わりの本の姿勢を caddy の座標で写す(yaw は回さない)"""
            env.seed(sd)
            try:
                env.reset()
            except Exception:
                return None, "reset"
            sim = env.sim
            s0, _ = sim.model.get_joint_qpos_addr(f"{x}_joint0")
            if use_scan and not place_scan(env, x, frm, s0, rng):
                return None, "scan"
            if borrow:
                cn, rp, rq = borrow[:3]; cb = sim.model.body_name2id(f"{cn}_main")
                v0, v1 = sim.model.get_joint_qvel_addr(f"{x}_joint0")
                sim.data.qpos[s0:s0 + 3] = sim.data.body_xpos[cb] + sim.data.body_xmat[cb].reshape(3, 3) @ rp
                sim.data.qpos[s0 + 3:s0 + 7] = MIS.quat_mul(sim.data.body_xquat[cb].copy(), rq)
                sim.data.qvel[v0:v1] = 0
                sim.forward()
            for _ in range(10):
                env.step(np.zeros(dim))
            if not all(pred_status(env, [(fk, x, frm)])):
                if a.debug:
                    print(f"   {sd} scan={use_scan}: from 不成立(10 step 後) X {np.round(sim.data.qpos[s0:s0 + 3], 3)}", flush=True)
                return None, "from"
            # 直立のまま yaw だけ回す(傾いていれば触らない = 横倒しが既定の物)
            q0 = np.asarray(sim.data.qpos[s0 + 3:s0 + 7]).copy()
            tilted = MIS.upz_deg(q0) > 10
            if not tilted and not borrow:
                yr = yaw_range(x, frm)
                yaw = rng.uniform(-yr, yr)
                q = MIS.quat_mul(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), q0)
                sim.data.qpos[s0 + 3:s0 + 7] = q
                sim.data.qpos[s0 + 2] += 0.003
                va = sim.model.get_joint_qvel_addr(f"{x}_joint0")
                sim.data.qvel[va[0]:va[1]] = 0
                sim.forward()
            done = False
            for _ in range(a.settle):
                _, _, done, _ = env.step(np.zeros(dim))
            if done:
                return None, "done"
            if not all(pred_status(env, [(fk, x, frm)])):
                if a.debug:
                    print(f"   {sd} scan={use_scan}: from 不成立(yaw + {a.settle} step 後) X {np.round(sim.data.qpos[s0:s0 + 3], 3)}", flush=True)
                return None, "from"
            st = np.asarray(sim.get_state().flatten(), np.float64).copy()
            # 検証(公式の注入手順)
            env.reset(); sim = env.sim; sim.set_state_from_flattened(st); sim.forward()
            obs = None
            for _ in range(10):
                obs, _, done, _ = env.step(np.zeros(dim))
            base = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                    if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos")}
            for _ in range(40):
                obs, _, done, _ = env.step(np.zeros(dim))
            if done or all(pred_status(env, goal_states(env))):
                return None, "goal"
            bad = None
            for n, p0 in base.items():
                c = obs.get(n + "_pos")
                if c is None:
                    continue
                dd = float(np.linalg.norm(np.asarray(c) - p0))
                if n == x:
                    if dd > 0.003:
                        bad = "moved"; break
                elif n not in ooi and dd > 0.001:
                    bad = "other"; break
            if bad is None and not tilted and MIS.upz_deg(np.asarray(sim.data.qpos[s0 + 3:s0 + 7])) > 5:
                bad = "tilt"
            if bad is None and not all(pred_status(env, [(fk, x, frm)])):
                bad = "from"
            if bad:
                if a.debug:
                    print(f"   {sd} scan={use_scan}: 検証で却下 {bad} X {np.round(sim.data.qpos[s0:s0 + 3], 3)} 基準 {np.round(base.get(x, np.zeros(3)), 3)}", flush=True)
                return None, bad
            return st, None

        try:
            env.sim.model.get_joint_qpos_addr(f"{x}_joint0")
        except Exception:
            print(f"[{i}] ✗ 関節が無い {x}", flush=True); env.close(); continue
        is_site = frm in env.sim.model.site_names
        borrows = borrow_poses(stem, x, frm) if a.borrow else []
        if a.borrow and borrows:
            print(f"   人手デモの終わりから caddy 座標の本の姿勢 {len(borrows)} 本({borrows[0][3]})", flush=True)
        tr = 0
        n_want, n_tries = nmap.get(stem, (a.n, a.tries))
        for tr in range(n_tries):
            if len(keep) >= n_want:
                break
            sd = a.seed * 100_000 + (h % 9973) * 10 + tr
            st, why = attempt(sd, False)
            if st is None and why in ("from", "moved") and a.scan and is_site:
                # ★ 普通に置いて区画から外れた/動いたときだけ、同じ種(同じ配置)で高さを探して置き直す(普通の課題の分布は変えない)
                st, why2 = attempt(sd, True)
                if st is not None:
                    stats["scan_ok"] = stats.get("scan_ok", 0) + 1
                else:
                    why = why2
            if st is None and borrows:
                # ★ 仕切りの本: 人手デモの終わりの姿勢を写す(試行ごとに別のエピソード)
                st, why3 = attempt(sd, False, borrows[tr % len(borrows)])
                if st is not None:
                    stats["borrow_ok"] = stats.get("borrow_ok", 0) + 1
                else:
                    why = why3
            if st is None:
                stats[why] = stats.get(why, 0) + 1; continue
            keep.append(st)
        env.close()
        if keep:
            torch.save(np.stack(keep), out / f"{stem}.pruned_init"); n_ok += 1
        print(f"[{i}/{len(stems)}] {'✓' if keep else '✗'} {stem[:60]:62} {len(keep)}/{n_want}(試行 {tr + 1}、却下 {stats})"
              f" {(time.time() - t0) / i:.0f}秒/課題", flush=True)
    print(f"INIT_GRID_END {n_ok}/{len(stems)} 課題に init", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
