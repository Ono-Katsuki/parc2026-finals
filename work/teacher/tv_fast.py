#!/usr/bin/env python3
"""★ 10/30 夜 先生 v1 の速い版(引き出し・扉・つまみ・押す課題、pp_direct の型に入らない残りの穴)。記録 records/2026-10-30/r3x.md。
先生 v1 と同じく人手(hphase)の区間(掴む・関節・押す、teacher_v1.lib_for / windows / human_traj)を相手の座標でなぞるが、
  - 区間の頭までは直線・ほぼ最高速(上がる → 真上 → 降りる、pp_direct の move と同じ P 制御)
  - 区間の中は人手の軌道を stride 本おきに間引いた点を順に追う(= 人手の stride 倍の速さ。腕が追いつかない所は自然に遅れる)
  - グリッパは人手のその点の指令
人手のペース(最高速の 4 割強)では 300 step に入らない課題を入れる。成功の判定・保存は pp_direct と同じ(最初の done で切る・非対象物 1mm・300 step)。
  python tv_fast.py --tasks-file <一覧> --out <dir> [--tries 6] [--stride 2]
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

KIT = Path("/work/kit") if Path("/work/kit").exists() else Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KIT / "work/teacher"), str(KIT), str(KIT / "work")]
import teacher_v1 as T1  # noqa: E402
from tv1_common import Envs, anchor_pose, nonint_p0, stem_for  # noqa: E402
from tv1_track import to_world, yaw_R, full_R  # noqa: E402
from rh_official import Rec  # noqa: E402
from robosuite.utils import transform_utils as T  # noqa: E402

MAXS = 300


def run_task(E, tid, cat, out, a):
    stem = stem_for(tid)
    if not stem:
        print(f"{tid[:70]}: 飛ばす(人手の stem なし)", flush=True); return None
    goal, lib, canon = T1.lib_for(stem)
    if not lib:
        print(f"{tid[:70]}: 飛ばす(人手の区間なし)", flush=True); return None
    info, env, interest = E.make(tid)
    init = E.em.get_perturbed_init_states(info, E.PC(), 1)
    dim = env.robots[0].action_dim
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
    res = None
    for k in range(a.tries):
        t_start = time.time(); cur["p0"] = None
        random.seed(42); np.random.seed(42)
        env.reset(); env.sim.set_state_from_flattened(init[0]); env.sim.forward()
        obs = None
        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros(dim))
        rec = Rec(record=True); p0 = nonint_p0(obs, interest)
        dlog.clear(); vlog.clear(); cur["p0"] = p0; cur["dmax"] = {}
        prev = {"a": np.zeros(6, np.float32)}; st = {"obs": obs}; log = []; why = ""

        def step(act, label):
            rec.push(st["obs"], act, label); st["obs"], _, _, _ = env.step(act)

        def move(p_t, R_, grip, vmax=1.0, tol=0.012, max_steps=60, kp=1.5, rot_gain=1.0, rtol=0.06, acc=0.35):
            for _ in range(max_steps):
                if any(dlog) or len(rec.acts) >= MAXS:
                    return False
                o = st["obs"]
                cur_ = np.asarray(o["robot0_eef_pos"], np.float64); err = np.asarray(p_t, np.float64) - cur_
                Rc = T.quat2mat(np.asarray(o["robot0_eef_quat"], np.float64)); aa = T.quat2axisangle(T.mat2quat(R_ @ Rc.T))
                if float(np.linalg.norm(err)) < tol and float(np.linalg.norm(aa)) < rtol:
                    return True
                ap_ = err / 0.05 * kp; nr = float(np.linalg.norm(ap_))
                if nr > vmax:
                    ap_ *= vmax / nr
                a6 = np.concatenate([ap_, np.clip(aa / 0.5 * rot_gain, -1.0, 1.0)]).astype(np.float32)
                d6 = a6 - prev["a"]; dn = float(np.linalg.norm(d6))
                if dn > acc:
                    a6 = prev["a"] + d6 * (acc / dn)
                prev["a"] = a6.copy()
                act = np.zeros(dim, np.float32); act[:6] = a6; act[6] = grip
                step(act, "move")
            return False

        def eef():
            return np.asarray(st["obs"]["robot0_eef_pos"], np.float64)

        holding = False
        for (kind, key) in canon:
            refs = [d for d in lib if any(s["kind"] == kind and s["key"] == key for s in d["segs"])]
            if not refs:
                why = f"{kind}:{key} の人手なし"; break
            d = refs[k % len(refs)]
            seg = next(s for s in d["segs"] if s["kind"] == kind and s["key"] == key)
            n0 = len(rec.acts)
            for (anc, yaw_only, ts, te, held) in T1.windows(d, seg, goal):
                ht = T1.human_traj(d, anc, yaw_only, ts, te, held)
                ca = anchor_pose(env, anc)
                if ht is None or ca is None:
                    why = f"基準 {anc} が無い"; break
                Pr, Rr, gcmd, obj0, hact, aR_h = ht
                aR = yaw_R(ca[3:]) if yaw_only else full_R(ca[3:])
                Pw, Rw = to_world(Pr, Rr, ca[:3], aR)
                if obj0 is not None and f"{held}_pos" in st["obs"]:
                    h_off = Pw[0] - (obj0 @ aR.T + ca[:3])
                    o_off = eef() - np.asarray(st["obs"][f"{held}_pos"], np.float64)
                    Pw = Pw + (o_off - h_off)
                g0 = 1.0 if holding else -1.0
                hz = max(float(eef()[2]), float(Pw[0][2]) + a.clear)
                if float(np.linalg.norm(Pw[0] - eef())) > 0.08:   # 区間の頭へ: 上がる → 真上 → 降りる
                    move([eef()[0], eef()[1], hz], Rw[0], g0, tol=0.02, max_steps=25)
                    move([Pw[0][0], Pw[0][1], hz], Rw[0], g0, tol=0.015, max_steps=60)
                move(Pw[0], Rw[0], g0, vmax=0.8, tol=0.01, max_steps=30)
                idx = list(range(0, len(Pw), a.stride)) + [len(Pw) - 1]
                for i in idx:
                    g = 1.0 if gcmd[i] > 0 else -1.0
                    move(Pw[i], Rw[i], g, tol=0.008, max_steps=a.wp_steps, rtol=0.08)
                    if any(dlog) or len(rec.acts) >= MAXS:
                        break
                holding = bool(gcmd[-1] > 0)
                if any(dlog) or len(rec.acts) >= MAXS:
                    break
            log.append(f"{kind}:{key} 人手 {d['i']}・{len(rec.acts) - n0} step")
            if why or any(dlog) or len(rec.acts) >= MAXS:
                break
        n_wait = 0
        while not any(dlog) and len(rec.acts) < MAXS and not why and n_wait < 20:
            act = np.zeros(dim, np.float32); act[6] = 1.0 if holding else -1.0; step(act, "wait"); n_wait += 1
        td = dlog.index(True) if any(dlog) else None
        T_ = (td + 1) if td is not None else len(rec.acts)
        col = (vlog[td] if td is not None else max(vlog, default=0.0)) > 0.001
        ok = td is not None and not col and T_ <= MAXS
        cname = max(cur["dmax"], key=cur["dmax"].get) if cur["dmax"] else ""; cmax = max(cur["dmax"].values(), default=0.0)
        print(f"  [{k}] {'成功' if ok else '失敗'} {T_} step done={td is not None} 接触={col}{f' {cname} {cmax * 1000:.1f}mm' if col else ''} "
              f"{why} | {' / '.join(log)} | {time.time() - t_start:.0f}秒", flush=True)
        if ok:
            del rec.acts[T_:], rec.states[T_:], rec.front[T_:], rec.wrist[T_:]
            act = np.stack(rec.acts)[:, :7].astype(np.float32); stt = np.stack(rec.states).astype(np.float32)
            fr = np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.front), np.uint8)
            wr = np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.wrist), np.uint8)
            aj = act[:, :6].astype(np.float64); jk = float(np.sqrt((np.diff(aj, n=3, axis=0) ** 2).mean()) / 0.05 ** 3)
            m = {"task_id": tid, "category": cat.get(tid, ""), "instruction": info.language, "round": 43, "seed0": 42, "init_off": 0,
                 "model_id": "tv_fast", "max_steps": MAXS,
                 "episodes": [{"seed": 42, "success": True, "collided": False, "max_disp": vlog[T_ - 1], "steps": T_, "jerk": jk, "sparc": None,
                               "path_len": float(np.linalg.norm(np.diff(stt[:, :3], axis=0), axis=1).sum())}],
                 "maker": {"kind": "tv_fast", "try": k, "stride": a.stride, "log": log}}
            name = f"{tid[:110]}_{hashlib.sha1(tid.encode()).hexdigest()[:8]}.npz"
            np.savez_compressed(out / name, meta=json.dumps(m, ensure_ascii=False), action_0=act, state_0=stt, front_0=fr, wrist_0=wr)
            res = T_
            break
    env.close()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-file", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tc", default=str(KIT / "work/evalcfg/tc.json"))
    ap.add_argument("--tries", type=int, default=6); ap.add_argument("--workdir", default="/tmp/tv_fast_wd")
    ap.add_argument("--stride", type=int, default=2, help="人手の軌道を何点おきに追うか(= 人手の何倍の速さ)")
    ap.add_argument("--wp-steps", type=int, default=3, help="1 点あたりの最大 step")
    ap.add_argument("--clear", type=float, default=0.08)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    si, sn = (int(x) for x in a.shard.split("/"))
    tids = [l.strip() for l in open(a.tasks_file) if l.strip()]
    tids = [t for i, t in enumerate(tids) if i % sn == si]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tc = json.load(open(a.tc)); cat = {r["name"]: r["category"] for rows in tc.values() for r in rows}
    done = {json.loads(str(np.load(f, allow_pickle=True)["meta"]))["task_id"] for f in out.glob("*.npz")}
    tids = [t for t in tids if t not in done]
    print(f"{len(tids)} 課題(済み {len(done)})", flush=True)
    E = Envs(tids, f"{a.workdir}_{si}")
    n_ok = 0
    for i, tid in enumerate(tids, 1):
        t0 = time.time()
        r = run_task(E, tid, cat, out, a)
        n_ok += r is not None
        print(f"[{i}/{len(tids)}] {tid[:80]} → {'成功 ' + str(r) + ' step' if r else '失敗'} | 累計 {n_ok} | {time.time() - t0:.0f}秒", flush=True)
    print(f"TVF_DONE {n_ok}/{len(tids)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
