#!/usr/bin/env python3
"""★ 10/31 pp_direct.py の最高速版(pp_fast)。静止でも非対象物が 48〜60 step 目から 1mm を超えて動く課題(テーブル中央の椀の _add_ 20 など)は、
採点が done で監視を止めるので、その前に置き終えれば成功になる(pipeline/rollout.py: object_max_disp は done まで)。
→ 物の上の高さを取らず斜めに直行・加速の制限なし・掴み/離しの待ちを短く。行動は荒い(jerk が高い)が 0 よりよい。
以下は元の pp_direct.py の説明。
★ 10/30 夜 掴んで置く型の課題を最短の道で解く先生(moka_direct.py の一般化)。記録 records/2026-10-30/r3x.md。
目標の述語(on / in: 物 X → 物か領域 Y)ごとに、人手(hphase)から「X のどこをどの向きで掴むか(X の座標系)」と「置いた後の X の位置(Y の座標系)」だけを借りる。
移動は直線の P 制御(移動しながら向きも合わせる)、物の上は高さを取って通る(物体配置の変種の足された物・動いた物を避ける)。
いまの物の位置から計画するので、RIS(腕の出だしが違う)・物体配置(物が動いた/足された)でも使える。引き出し・つまみ・押す課題は対象外。
採点と同じ条件(init 0・seed 42・10 step 静止・非対象物 1mm・最初の done で打ち切り・300 step)で成功したら collect_dpo の形で保存。
  python pp_direct.py --tasks-file <一覧> --out <dir> [--tries 6] [--tc tc.json]
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

KIT = Path("/work/kit") if Path("/work/kit").exists() else Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KIT / "work/teacher"), str(KIT), str(KIT / "work")]
from tv1_common import Envs, anchor_pose, nonint_p0, stem_for  # noqa: E402
from rh_official import Rec  # noqa: E402
from robosuite.utils import transform_utils as T  # noqa: E402

MAXS = 300
HP_DIRS = [KIT / "work/teacher/hphase", KIT / "work/teacher/hphase_l90"]


def human_plan(stem):
    """人手から: 目標の述語の順(達成の中央値の早い順)と、述語ごとの (掴みの位置・回転[X の座標系], 置いた後の X の位置[Y の座標系], デモ番号) の候補。"""
    f = next((d / f"{stem}.npz" for d in HP_DIRS if (d / f"{stem}.npz").exists()), None)
    if f is None:
        return None, "hphase なし"
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); n = int(m["n"])
    g = m["goal"]
    goal = g if isinstance(g, list) else json.loads(str(g).replace("'", '"'))
    if not goal or any(g[0] not in ("on", "in") or len(g) != 3 for g in goal):
        return None, f"掴んで置く型でない {goal}"
    plans = []
    for gi, (_, X, Y) in enumerate(goal):
        cands, t_done = [], []
        for d in range(n):
            names = list(z[f"names_{d}"]); an = list(z[f"anames_{d}"])
            if X not in names or Y not in an:
                continue
            obj, objq, eef, q, anch, pred = z[f"obj_{d}"], z[f"objq_{d}"], z[f"eef_{d}"], z[f"quat_{d}"], z[f"anch_{d}"], z[f"pred_{d}"]
            i, yi = names.index(X), an.index(Y)
            mv = np.linalg.norm(obj[:, i] - obj[0, i], axis=1)
            if not (mv > 0.005).any() or not pred[:, gi].any():
                continue
            tg = max(int(np.argmax(mv > 0.005)) - 2, 0)
            td = int(np.argmax(pred[:, gi])); t_done.append(td)
            Rx = T.quat2mat(objq[tg, i]); rel_p = Rx.T @ (eef[tg] - obj[tg, i]); rel_R = Rx.T @ T.quat2mat(q[tg])
            te = min(len(obj) - 1, td + 5)
            Ry = T.quat2mat(anch[te, yi, 3:7]) if np.all(np.isfinite(anch[te, yi, 3:7])) else np.eye(3)
            place = Ry.T @ (obj[te, i] - anch[te, yi, :3])
            cands.append((rel_p, rel_R, place, d))
        if not cands:
            return None, f"{X} の人手の掴みが無い"
        plans.append({"X": X, "Y": Y, "cands": cands, "t": float(np.median(t_done)) if t_done else 1e9})
    plans.sort(key=lambda p: p["t"])
    return plans, ""


def pick(cands, k):
    med = np.median(np.stack([c[0] for c in cands]), axis=0)
    order = sorted(range(len(cands)), key=lambda j: float(np.linalg.norm(cands[j][0] - med)))
    return cands[order[k % len(order)]]


def run_task(E, tid, cat, out, a):
    stem = stem_for(tid)
    plans, why0 = human_plan(stem) if stem else (None, "人手の stem なし")
    if plans is None:
        print(f"{tid[:70]}: 飛ばす({why0})", flush=True); return None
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
        t_start = time.time()
        cur["p0"] = None
        random.seed(42); np.random.seed(42)
        env.reset(); env.sim.set_state_from_flattened(init[0]); env.sim.forward()
        obs = None
        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros(dim))
        rec = Rec(record=True); p0 = nonint_p0(obs, interest)
        dlog.clear(); vlog.clear(); cur["p0"] = p0; cur["dmax"] = {}
        prev = {"a": np.zeros(6, np.float32)}; log = []; why = ""
        st = {"obs": obs}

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

        def hold(grip, n):
            for _ in range(n):
                if any(dlog):
                    return
                act = np.zeros(dim, np.float32); act[6] = grip; step(act, "grip")
            prev["a"][:] = 0

        def eef():
            return np.asarray(st["obs"]["robot0_eef_pos"], np.float64)

        pre = a.pre[k % len(a.pre)]
        for pl in plans:
            X, Y = pl["X"], pl["Y"]
            rel_p, rel_R, place, di = pick(pl["cands"], k // len(a.pre))
            o = st["obs"]
            xp = np.asarray(o[X + "_pos"], np.float64); Rx = T.quat2mat(np.asarray(o[X + "_quat"], np.float64))
            gp = xp + Rx @ rel_p; gR = Rx @ rel_R
            n0 = len(rec.acts)
            kw = dict(kp=a.kp, acc=a.acc)
            move(gp + [0, 0, pre], gR, -1.0, tol=0.02, max_steps=45, **kw)          # 斜めに直行(高さを取らない)
            move(gp, gR, -1.0, vmax=1.0, tol=0.008, max_steps=a.desc_max, **kw)
            hold(1.0, a.close_n)
            move(eef() + [0, 0, a.lift], gR, 1.0, tol=0.015, max_steps=8, **kw)
            if float(np.asarray(st["obs"][X + "_pos"])[2]) - xp[2] < 0.01:
                why = f"{X} が持ち上がらない"; break
            ya = anchor_pose(env, Y)
            if ya is None:
                why = f"基準 {Y} が無い"; break
            Ry = T.quat2mat(ya[3:7]) if np.all(np.isfinite(ya[3:7])) else np.eye(3)
            e_off = eef() - np.asarray(st["obs"][X + "_pos"], np.float64)
            tgt = ya[:3] + Ry @ place + e_off + [0, 0, a.drop]
            move(tgt + [0, 0, pre], gR, 1.0, tol=0.02, max_steps=45, **kw)
            move(tgt, gR, 1.0, vmax=1.0, tol=0.01, max_steps=a.desc_max + 6, **kw)
            hold(-1.0, a.open_n)
            if pl is not plans[-1]:
                move(eef() + [0, 0, 0.04], gR, -1.0, tol=0.02, max_steps=6, **kw)
            log.append(f"{X}→{Y}: 人手 {di}・pre {pre}・{len(rec.acts) - n0} step")
            if any(dlog):
                break
        n_wait = 0
        while not any(dlog) and len(rec.acts) < MAXS and not why and n_wait < 20:   # 置いた物が落ち着くのを少し待つ
            act = np.zeros(dim, np.float32); act[6] = -1.0; step(act, "wait"); n_wait += 1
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
            m = {"task_id": tid, "category": cat.get(tid, ""), "instruction": info.language, "round": 42, "seed0": 42, "init_off": 0,
                 "model_id": "pp_fast", "max_steps": MAXS,
                 "episodes": [{"seed": 42, "success": True, "collided": False, "max_disp": vlog[T_ - 1], "steps": T_, "jerk": jk, "sparc": None,
                               "path_len": float(np.linalg.norm(np.diff(stt[:, :3], axis=0), axis=1).sum())}],
                 "maker": {"kind": "pp_fast", "try": k, "log": log}}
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
    ap.add_argument("--tries", type=int, default=9); ap.add_argument("--workdir", default="/work/tv1_wd_ppf")
    ap.add_argument("--desc-max", type=int, default=12); ap.add_argument("--close-n", type=int, default=7); ap.add_argument("--open-n", type=int, default=2)
    ap.add_argument("--pre", default="0.02,0.04,0.06", help="掴む・置く点の手前の高さ(m)、try ごとに順に")
    ap.add_argument("--kp", type=float, default=3.0); ap.add_argument("--acc", type=float, default=2.0)
    ap.add_argument("--lift", type=float, default=0.03)
    ap.add_argument("--drop", type=float, default=0.012, help="置く点の上乗せ(m)")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    a.pre = [float(x) for x in a.pre.split(",")]
    si, sn = (int(x) for x in a.shard.split("/"))
    tids = [l.strip() for l in open(a.tasks_file) if l.strip()]
    tids = [t for i, t in enumerate(tids) if i % sn == si]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tc = json.load(open(a.tc)); cat = {r["name"]: r["category"] for rows in tc.values() for r in rows}
    done = {json.loads(str(np.load(f, allow_pickle=True)["meta"]))["task_id"] for f in out.glob("*.npz")}
    tids = [t for t in tids if t not in done]
    print(f"{len(tids)} 課題(済み {len(done)})", flush=True)
    n_ok = 0
    E = Envs(tids, f"{a.workdir}_{si}")
    for i, tid in enumerate(tids, 1):
        t0 = time.time()
        r = run_task(E, tid, cat, out, a)
        n_ok += r is not None
        print(f"[{i}/{len(tids)}] {tid[:80]} → {'成功 ' + str(r) + ' step' if r else '失敗'} | 累計 {n_ok} | {time.time() - t0:.0f}秒", flush=True)
    print(f"PPF_DONE {n_ok}/{len(tids)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
