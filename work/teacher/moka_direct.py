#!/usr/bin/env python3
"""★ 10/30 夜 KITCHEN_SCENE8「moka pot 2 つをコンロに」を最短の道で解く先生(ユーザーの指示→ どの変種も成功 0 の基タスク)。
人手(hphase、359〜457 step)と先生 v1(人手の区間を 1.35 倍で追う)はどちらも 300 step に収まらない(人手の平均速度は最高速の 4 割強)。
→ 人手からは「鍋のどこを・どの向きで掴むか(鍋の座標系)」と「コンロの調理領域のどこに置くか」だけを借り、移動は直線・ほぼ最高速(transit_smooth)。
   順は人手と同じ moka_pot_2 → moka_pot_1。コンロは init で点いている(Turnon は最初から真)。
採点と同じ条件(init 0・seed 42・10 step 静止の後・非対象物 1mm・300 step)で成功したら collect_dpo の形で保存 → 移植(r3_transplant)で兄弟の変種へ。
  python moka_direct.py <task_id> --out <dir> [--tries 6]
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

KIT = Path("/work/kit") if Path("/work/kit").exists() else Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KIT / "work/teacher"), str(KIT), str(KIT / "work")]
from tv1_common import Envs, anchor_pose, nonint_p0  # noqa: E402
from tv1_track import transit_smooth  # noqa: E402
from rh_official import Rec  # noqa: E402
from robosuite.utils import transform_utils as T  # noqa: E402

HP = KIT / "work/teacher/hphase/KITCHEN_SCENE8_put_both_moka_pots_on_the_stove.npz"
POTS = ("moka_pot_2", "moka_pot_1")   # 人手と同じ順(2 を先に)
MAXS = 300


def human_poses():
    """人手 20 本から: 鍋が動き出す 2 step 前の手先(鍋の座標系の位置・回転)と、最後の鍋の位置(調理領域からのずれ)。"""
    z = np.load(HP, allow_pickle=True); n = int(json.loads(str(z["meta"]))["n"])
    names = list(z["names_0"]); an = list(z["anames_0"]); ci = an.index("flat_stove_1_cook_region")
    out = {p: [] for p in POTS}
    for d in range(n):
        obj, objq, eef, q, anch = z[f"obj_{d}"], z[f"objq_{d}"], z[f"eef_{d}"], z[f"quat_{d}"], z[f"anch_{d}"]
        for p in POTS:
            i = names.index(p)
            mv = np.linalg.norm(obj[:, i] - obj[0, i], axis=1)
            if not (mv > 0.005).any():
                continue
            tg = max(int(np.argmax(mv > 0.005)) - 2, 0)
            Rp = T.quat2mat(objq[tg, i]); rel_p = Rp.T @ (eef[tg] - obj[tg, i]); rel_R = Rp.T @ T.quat2mat(q[tg])
            place = obj[-1, i] - anch[-1, ci, :3]
            out[p].append((rel_p, rel_R, place, d))
    return out


def pick_cand(lst, k):
    """位置の中央値に近い順の k 番目(掴み方と置き場所は同じデモから一緒に借りる)。"""
    med = np.median(np.stack([x[0] for x in lst]), axis=0)
    order = sorted(range(len(lst)), key=lambda j: float(np.linalg.norm(lst[j][0] - med)))
    return lst[order[k % len(order)]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id"); ap.add_argument("--out", required=True)
    ap.add_argument("--tries", type=int, default=6); ap.add_argument("--vmax", type=float, default=1.0)
    ap.add_argument("--workdir", default="/work/tv1_wd_moka")
    ap.add_argument("--grasp-tol", type=float, default=0.008); ap.add_argument("--strict", action="store_true"); ap.add_argument("--debug", action="store_true")
    ap.add_argument("--desc-max", type=int, default=12); ap.add_argument("--close-n", type=int, default=8); ap.add_argument("--open-n", type=int, default=5)
    a = ap.parse_args()
    H = human_poses()
    print({p: len(v) for p, v in H.items()}, flush=True)
    E = Envs([a.task_id], a.workdir)
    info, env, interest = E.make(a.task_id)
    init = E.em.get_perturbed_init_states(info, E.PC(), 1)
    dim = env.robots[0].action_dim
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # ★ 採点は最初に done になった step で打ち切る → 各 step の done と(非対象物の)最大変位を記録して、そこで切る
    dlog, vlog, cur = [], [], {"p0": None, "dmax": {}}
    _step0 = env.step

    def _step(act):
        o, r, d_, i = _step0(act)
        if cur["p0"] is not None:
            for kk, v in cur["p0"].items():
                c = o.get(kk + "_pos")
                if c is not None:
                    cur["dmax"][kk] = max(cur["dmax"].get(kk, 0.0), float(np.sum(np.abs(np.asarray(c) - v))))
            dlog.append(bool(d_)); vlog.append(max(cur["dmax"].values(), default=0.0))
        return o, r, d_, i
    env.step = _step

    def reset():
        random.seed(42); np.random.seed(42)
        env.reset(); env.sim.set_state_from_flattened(init[0]); env.sim.forward()
        o = None
        for _ in range(10):
            o, _, _, _ = env.step(np.zeros(dim))
        return o

    for k in range(a.tries):
        t_start = time.time()
        cur["p0"] = None; obs = reset(); rec = Rec(record=True); p0 = nonint_p0(obs, interest); dmax = {}; done = False; log = []
        dlog.clear(); vlog.clear(); cur["p0"] = p0; cur["dmax"] = {}

        def watch(o):
            for kk, v in p0.items():
                c = o.get(kk + "_pos")
                if c is not None:
                    dmax[kk] = max(dmax.get(kk, 0.0), float(np.sum(np.abs(np.asarray(c) - v))))

        def step(act, label):
            nonlocal obs, done
            rec.push(obs, act, label); obs, _, d_, _ = env.step(act); done = done or bool(d_); watch(obs)

        def go(p, R_, grip, vmax, tol, clear, max_steps=120):
            nonlocal obs, done
            ok, obs, n, d_ = transit_smooth(env, obs, rec, np.asarray(p, np.float64), R_, watch, dim, clear, grip,
                                            vmax=vmax, acc=0.15, tol=tol, max_steps=max_steps, stop_above=True)
            done = done or bool(d_)
            if not ok and a.debug:
                cur_ = np.asarray(obs["robot0_eef_pos"], np.float64); Rc = T.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64))
                print(f"   届かない: 残り {np.round(np.asarray(p) - cur_, 3)}・回転のずれ {np.linalg.norm(T.quat2axisangle(T.mat2quat(R_ @ Rc.T))):.2f} rad", flush=True)
            return ok

        prev = {"a": np.zeros(6, np.float32)}

        def move(p_t, R_, grip, vmax=1.0, tol=0.012, max_steps=60, kp=1.5, rot_gain=1.0, rtol=0.06, acc=0.35):
            """直線の P 制御(移動しながら向きも合わせる)。1 step の変化を acc に抑えて角を作らない。"""
            for _ in range(max_steps):
                cur_ = np.asarray(obs["robot0_eef_pos"], np.float64); err = np.asarray(p_t, np.float64) - cur_
                Rc = T.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64)); aa = T.quat2axisangle(T.mat2quat(R_ @ Rc.T))
                if float(np.linalg.norm(err)) < tol and float(np.linalg.norm(aa)) < rtol:
                    return True
                ap_ = err / 0.05 * kp; nr = float(np.linalg.norm(ap_))
                if nr > vmax:
                    ap_ *= vmax / nr
                ar_ = np.clip(aa / 0.5 * rot_gain, -1.0, 1.0)
                a6 = np.concatenate([ap_, ar_]).astype(np.float32)
                d6 = a6 - prev["a"]; dn = float(np.linalg.norm(d6))
                if dn > acc:
                    a6 = prev["a"] + d6 * (acc / dn)
                prev["a"] = a6.copy()
                act = np.zeros(dim, np.float32); act[:6] = a6; act[6] = grip
                step(act, "move")
            return False

        def align(R_, grip, max_steps=30, tol=0.05):
            """その場で向きだけ合わせる(transit_smooth の向きの寄せは弱く、降りる途中で指が鍋に当たっていた)。"""
            for _ in range(max_steps):
                Rc = T.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64))
                aa = T.quat2axisangle(T.mat2quat(R_ @ Rc.T))
                if float(np.linalg.norm(aa)) < tol:
                    return True
                act = np.zeros(dim, np.float32); act[3:6] = np.clip(aa / 0.5 * 0.8, -0.5, 0.5); act[6] = grip
                step(act, "align")
            return False
        why = ""
        for p in POTS:
            rel_p, rel_R, place, di = pick_cand(H[p], k)
            pp = np.asarray(obs[p + "_pos"], np.float64); Rp = T.quat2mat(np.asarray(obs[p + "_quat"], np.float64))
            gp = pp + Rp @ rel_p; gR = Rp @ rel_R
            cz = float(np.asarray(obs["robot0_eef_pos"])[2])
            n_ = len(rec.acts)

            def lap(lb):
                nonlocal n_
                tm.append(f"{lb}{len(rec.acts) - n_}"); n_ = len(rec.acts)
            tm = []
            if not move(gp + [0, 0, 0.06], gR, -1.0, vmax=a.vmax, tol=0.012, max_steps=80):
                why = f"{p} の真上に届かない"; break
            lap("上")
            move(gp, gR, -1.0, vmax=0.6, tol=0.008, max_steps=a.desc_max); lap("降")
            for _ in range(a.close_n):
                act = np.zeros(dim, np.float32); act[6] = 1.0; step(act, "close")
            prev["a"][:] = 0; lap("閉")
            move(np.asarray(obs["robot0_eef_pos"], np.float64) + [0, 0, 0.08], gR, 1.0, vmax=1.0, tol=0.015, max_steps=15); lap("上げ")
            if float(np.asarray(obs[p + "_pos"])[2]) - pp[2] < 0.03:
                why = f"{p} が持ち上がらない"; break
            cook = anchor_pose(env, "flat_stove_1_cook_region")[:3]
            e_off = np.asarray(obs["robot0_eef_pos"], np.float64) - np.asarray(obs[p + "_pos"], np.float64)
            tgt = cook + place + e_off + [0, 0, 0.012]
            move(tgt + [0, 0, 0.04], gR, 1.0, vmax=a.vmax, tol=0.015, max_steps=70); lap("運")
            move(tgt, gR, 1.0, vmax=0.6, tol=0.01, max_steps=a.desc_max); lap("置")
            for _ in range(a.open_n):
                act = np.zeros(dim, np.float32); act[6] = -1.0; step(act, "open")
            prev["a"][:] = 0; lap("開")
            if p != POTS[-1]:
                move(np.asarray(obs["robot0_eef_pos"], np.float64) + [0, 0, 0.05], gR, -1.0, vmax=1.0, tol=0.02, max_steps=8); lap("退")
            log.append(f"{p}: 人手 {di}・{len(rec.acts)} step({' '.join(tm)})")
            if any(v > 0.001 for v in dmax.values()):
                why = f"{p} の後に接触 {max(dmax, key=dmax.get)} {max(dmax.values())*1000:.1f}mm"; break
        while not any(dlog) and len(rec.acts) < MAXS and not why:
            act = np.zeros(dim, np.float32); act[6] = -1.0; step(act, "wait")
        assert len(dlog) == len(rec.acts), (len(dlog), len(rec.acts))
        td = dlog.index(True) if any(dlog) else None
        T_ = (td + 1) if td is not None else len(rec.acts)
        done = td is not None
        col = (vlog[td] if td is not None else max(vlog, default=0.0)) > 0.001
        ok = done and not col and T_ <= MAXS
        if ok:   # 最初に done になった step で切る(採点と同じ)
            del rec.acts[T_:], rec.states[T_:], rec.front[T_:], rec.wrist[T_:]
        print(f"[{k}] {'成功' if ok else '失敗'} {T_} step done={done} 接触={col}{(' ' + max(dmax, key=dmax.get) + f' {max(dmax.values())*1000:.1f}mm') if col else ''} "
              f"{why} | {' / '.join(log)} | {time.time() - t_start:.0f}秒", flush=True)
        if ok:
            act = np.stack(rec.acts)[:, :7].astype(np.float32); st = np.stack(rec.states).astype(np.float32)
            fr = np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.front), np.uint8)
            wr = np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.wrist), np.uint8)
            aj = act[:, :6].astype(np.float64)
            jk = float(np.sqrt((np.diff(aj, n=3, axis=0) ** 2).mean()) / 0.05 ** 3)
            tc = json.load(open(KIT / "work/evalcfg/tc.json")); cat = {r["name"]: r["category"] for rows in tc.values() for r in rows}
            m = {"task_id": a.task_id, "category": cat.get(a.task_id, ""), "instruction": info.language, "round": 41, "seed0": 42, "init_off": 0,
                 "model_id": "moka_direct", "max_steps": MAXS,
                 "episodes": [{"seed": 42, "success": True, "collided": False, "max_disp": vlog[T_ - 1], "steps": T_,
                               "jerk": jk, "sparc": None, "path_len": float(np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1).sum())}],
                 "maker": {"kind": "moka_direct", "try": k, "log": log}}
            name = f"{a.task_id[:110]}_{hashlib.sha1(a.task_id.encode()).hexdigest()[:8]}.npz"
            np.savez_compressed(out / name, meta=json.dumps(m, ensure_ascii=False), action_0=act, state_0=st, front_0=fr, wrist_0=wr)
            print(f"保存 {out / name}", flush=True)
            env.close()
            return 0
    env.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
