#!/usr/bin/env python
"""★ 10/05 先生の経路の途中の場面も DPO の手本にする(「先生 K step → R1」の確認で K=8 より K=16 が続くなら)。

元の組は「R1 の失敗した状態 t0 で 先生の 8 step ≻ R1」の 1 チャンクだけ。先生が 8 step 動かした後の場面(t0+8, t0+16)では
R1 がまた元の癖に戻ることがあるので、その場面でも「先生の次の 8 step」を良い側にする(負け側は学習時に参照=R1 の出力、--dpo-loser ref)。
観測(画像・状態)は R1 の記録 + 先生の行動を sim で再生して作る(teacher_v0 / handback_check と同じ手順、手先 1mm 以内を確かめる)。
出力: work/pool_teacher_path/<良い側の名前>.npz(front_0 / wrist_0 / state_0 / action_0 = R1 の先頭 + 先生、0..t0+H の観測)
      work/dpo_pairs/<out>.json(元の組 + 経路の途中の組。途中の組は l と w が同じファイル = 負け側は必ず ref で学習する)

  ./venv/bin/python work/teacher/teacher_path_obs.py --ks 8,16 --shard 0/3
  ./venv/bin/python work/teacher/teacher_path_obs.py --merge --ks 8,16 --out work/dpo_pairs/teacher_pairs_path.json
"""
from __future__ import annotations
import argparse, csv, io, json, os, random, shutil, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path[:] = [q for q in sys.path if "PARC2026_final" not in q]
sys.path.insert(0, str(R / "work")); sys.path.insert(0, str(R))
POOL = "pool_teacher_path"


def jpg(img) -> bytes:   # collect_dpo の jpg と同じ(向きはそのまま、PIL の品質 85)
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(np.asarray(img, dtype=np.uint8)).save(b, "JPEG", quality=85)
    return b.getvalue()


def pack(frames) -> np.ndarray:   # collect_dpo の保存形式(4 バイトの長さ + JPEG の連結)
    return np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in frames), np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(R / "work/dpo_pairs/teacher_pairs.json"))
    ap.add_argument("--root", default=str(R / "work"))
    ap.add_argument("--ks", default="8,16", help="先生の経路の何 step 先の場面を足すか")
    ap.add_argument("--shard", default="0/1", help="i/n: 組を n 分割した i 番目だけ(並列用)")
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc.json"))
    ap.add_argument("--workdir", default="/tmp/tpath_wd")
    ap.add_argument("--merge", action="store_true", help="生成済みの npz から組の JSON だけ作る")
    ap.add_argument("--out", default=str(R / "work/dpo_pairs/teacher_pairs_path.json"))
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    ks = [int(x) for x in a.ks.split(",") if x.strip()]
    root = Path(a.root); dst = root / POOL; dst.mkdir(parents=True, exist_ok=True)
    pairs = json.loads(Path(a.pairs).read_text())

    if a.merge:
        out, n_add, n_miss = [dict(p, src=p.get("src", p["l"][:3])) for p in pairs], 0, 0   # ★ src = 元の R1 の 1 本(検証の分け方)
        for p in pairs:
            name = p["w"][1]; t0 = p["l"][3]; f = dst / name
            if not f.exists():
                n_miss += 1; continue
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
            for k in ks:
                t = t0 + k
                if t < m["n_obs"] and t + 8 <= len(z["action_0"]) and t < m.get("t_done", 10 ** 9):
                    q = {kk: v for kk, v in p.items() if kk not in ("l", "w")}
                    q.update({"l": [POOL, name, 0, t], "w": [POOL, name, 0, t], "path_k": k, "src": p.get("src", p["l"][:3])})
                    out.append(q); n_add += 1
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
        print(f"元の組 {len(pairs)} + 経路の途中 {n_add}(K={ks}、npz 無し {n_miss})→ {len(out)} 組 {a.out}", flush=True)
        return 0

    si, sn = (int(x) for x in a.shard.split("/"))
    todo = [p for i, p in enumerate(pairs) if i % sn == si and not (dst / p["w"][1]).exists()]
    print(f"shard {si}/{sn}: {len(todo)} 組(既にある分は飛ばす)", flush=True)
    if not todo:
        return 0
    metas = {}
    for p in todo:
        key = (p["l"][0], p["l"][1])
        if key not in metas:
            z = np.load(root / key[0] / key[1], allow_pickle=True)
            metas[key] = json.loads(str(z["meta"].item() if z["meta"].shape == () else z["meta"]))
    tc = json.load(open(a.tc)); suite_of = {t["name"]: (s, t["category"]) for s, L in tc.items() for t in L}
    tids = sorted({m["task_id"] for m in metas.values() if m["task_id"] in suite_of})
    ins = {m["task_id"]: m.get("instruction", "") for m in metas.values()}
    wd = Path(f"{a.workdir}_{si}"); wd.mkdir(parents=True, exist_ok=True)
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    rows = [{"task_num": i, "task_id": t, "instruction": ins[t], "libero_plus_id": i, "suite": suite_of[t][0],
             "category": suite_of[t][1], "difficulty_level": ""} for i, t in enumerate(tids)]
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    H = max(ks) + 8
    t_start = time.time(); n_ok = 0
    for j, p in enumerate(todo, 1):
        pool, fname, ep, t0 = p["l"]; m = metas[(pool, fname)]; info = infos.get(m["task_id"])
        if info is None:
            print(f"[{j}] 飛ばす(info なし)", flush=True); continue
        z = np.load(root / pool / fname, allow_pickle=True)
        acts = np.asarray(z[f"action_{ep}"], np.float32); st = np.asarray(z[f"state_{ep}"], np.float32)
        wa = np.asarray(np.load(root / p["w"][0] / p["w"][1], allow_pickle=True)["action_0"], np.float32)
        if not np.allclose(wa[:t0], acts[:t0]):
            print(f"[{j}] ★ 先頭が一致しない → 飛ばす", flush=True); continue
        N = len(m["episodes"]); seed0 = int(m.get("seed0", 42)); off0 = int(m.get("init_off") or 0)
        interest = set(parse_obj_of_interest(info.bddl_file))
        env = em.create_env(info)
        init = em.get_perturbed_init_states(info, PerturbationConfig(), N + off0)[off0:]
        seed = seed0 + ep
        random.seed(seed); np.random.seed(seed % (2 ** 32))
        env.reset(); env.sim.set_state_from_flattened(init[ep % len(init)]); env.sim.forward()
        dim = env.robots[0].action_dim
        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros(dim))
        p0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
              if k.endswith("_pos") and not k.startswith("robot0")
              and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}
        fr, wr, ss = [], [], []
        err = 0.0; t_done = None; col_at = None
        T = min(len(wa), t0 + H)
        for t in range(T):
            fr.append(jpg(obs["agentview_image"])); wr.append(jpg(obs["robot0_eye_in_hand_image"]))
            ss.append(np.concatenate([np.asarray(obs["robot0_eef_pos"], np.float32), np.asarray(obs["robot0_eef_quat"], np.float32),
                                      np.asarray(obs["robot0_gripper_qpos"], np.float32)]))
            if t < t0:
                err = max(err, float(np.abs(np.asarray(obs["robot0_eef_pos"]) - st[t][:3]).max()))
            obs, _, done, _ = env.step(wa[t])
            if col_at is None and any(float(np.sum(np.abs(np.asarray(obs.get(k + "_pos", v)) - v))) > 0.001 for k, v in p0.items()):
                col_at = t
            if done:
                t_done = t + 1; break
        env.close()
        if err > 0.001 or (col_at is not None and col_at < t0):
            print(f"[{j}] 飛ばす: 再生の誤差 {err*1000:.2f}mm / 先頭で接触 {col_at}", flush=True); continue
        n_obs = len(fr)
        if col_at is not None:   # 先生の区間で当てた(先生は最後まで成功したので一時的な押しのはず)→ その手前までの場面だけ使う
            n_obs = min(n_obs, col_at + 1)
        meta = {"task_id": m["task_id"], "category": m.get("category"), "instruction": m.get("instruction") or info.language,
                "src": [pool, fname, ep], "t0": t0, "n_obs": n_obs, "col_at": col_at,
                **({"t_done": t_done} if t_done is not None else {}), "episodes": [{"success": True, "steps": len(wa)}]}
        np.savez_compressed(dst / p["w"][1], meta=json.dumps(meta, ensure_ascii=False),
                            front_0=pack(fr[:n_obs]), wrist_0=pack(wr[:n_obs]), state_0=np.stack(ss[:n_obs]).astype(np.float32),
                            action_0=wa)
        n_ok += 1
        if j % 10 == 0 or j == len(todo):
            el = time.time() - t_start
            print(f"[{j}/{len(todo)}] 保存 {n_ok} | {el/j:.1f}秒/組 残り {(len(todo)-j)*el/j/60:.0f}分", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
