#!/usr/bin/env python3
"""LIBERO-90 の Objects Layout 変種(物体の追加)を作る(2026-09-29、T2 の 4 カテゴリの 1 つ)。

LIBERO-plus の `_add_N` 変種と同じ規則で作る(09/29 実測: 全シーン共通で 13 種の新物体から 1〜5 個を、
テーブル上の固定点 = ±5e-7 の極小領域・yaw 0 に置く。追加個数は 1〜5 が均等)。
  * 置き場所: 元の bddl の卓上領域の中心から離れた格子点を選ぶ(固定具 0.20m・物体 0.09m・追加物体同士 0.10m)。
  * 初期状態: 元の物体とロボットは libero_90 の init(または人手デモ自身の init)を**関節名で移し替え**、
    追加物体だけ reset の配置を使う(merge_state)。LIBERO-plus 本家も OL の init は 1 本だけ持つ。
  * 検査: 公式と同じ 10 step 後基準で 60 step 静止させ、どの物体も 1mm 以内。追加物体が落ちていないことも見る。
出力: bddl_files/<suite>/<base>_add_<k>.bddl、init_files/libero_newobj/<suite>/<base>_add_<k>.pruned_init((D,))、
      tc_l90.json に Objects Layout を追記(既存の OL 行は置き換え)。
使い方: ./venv/bin/python work/l90_objects_layout.py --k 4 [--limit 2 --png /tmp/l90_ol]
"""
import argparse
import collections
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
LP = Path(os.environ.get("PARC_LIBERO", Path.home() / "dev/LIBERO-plus")) / "libero/libero"


def new_object_types() -> list[str]:
    """LIBERO-plus の _add_ 変種で実際に追加されている物体の型(13 種)。"""
    types = collections.Counter()
    for s in ["libero_10", "libero_goal", "libero_object", "libero_spatial"]:
        for f in (LP / "bddl_files" / s).glob("*_add_*.bddl"):
            base = LP / "bddl_files" / s / (re.sub(r"_add_\d+$", "", f.stem) + ".bddl")
            if not base.exists():
                continue
            tb = base.read_text()
            for l in f.read_text().split("(:objects", 1)[1].split(")", 1)[0].splitlines():
                l = l.strip()
                if l and l not in tb and " - " in l:
                    types[l.split(" - ")[-1].strip()] += 1
    return sorted(types)


def parse_regions(text: str) -> dict:
    """{region 名: (target, [(x0,y0,x1,y1), ...])}"""
    out = {}
    block = text.split("(:regions", 1)[1].split("(:fixtures", 1)[0]
    for m in re.finditer(r"\((\w+)\s+\(:target (\w+)\)\s+\(:ranges \((.*?)\)\s*\)", block, re.S):
        boxes = [tuple(map(float, b.split())) for b in re.findall(r"\(([-\d.e\s]+)\)", m.group(3))]
        out[m.group(1)] = (m.group(2), boxes)
    return out


def section_names(text: str, key: str) -> set[str]:
    if f"(:{key}" not in text:
        return set()
    body = text.split(f"(:{key}", 1)[1].split("\n  )", 1)[0]
    names = set()
    for l in body.splitlines():
        if " - " in l:
            names |= set(l.split(" - ")[0].split())
    return names


def pick_points(text: str, n: int, rng: random.Random):
    regions = parse_regions(text)
    fixtures = section_names(text, "fixtures")
    tcount = collections.Counter(t for t, _ in regions.values())
    table = max((t for t in tcount if t.endswith("table")), key=lambda t: tcount[t], default=None)
    if table is None:
        return None, []
    # 卓上領域 → その領域に置かれる物(:init の (On x table_region))。固定具なら大きく避ける
    who = {}
    for m in re.finditer(r"\(On (\w+) (\w+)\)", text.split("(:init", 1)[1] if "(:init" in text else ""):
        who[m.group(2)] = m.group(1)
    occ = []
    for rname, (t, boxes) in regions.items():
        if t != table:
            continue
        obj = who.get(f"{table}_{rname}", "")
        rad = 0.20 if obj in fixtures else 0.09
        for x0, y0, x1, y1 in boxes:
            occ.append(((x0 + x1) / 2, (y0 + y1) / 2, rad))
    grid = [(x, y) for x in np.arange(-0.25, 0.2501, 0.05) for y in np.arange(-0.30, 0.3001, 0.05)]
    rng.shuffle(grid)
    pts = []
    for x, y in grid:
        if all((x - ox) ** 2 + (y - oy) ** 2 >= r * r for ox, oy, r in occ) and \
           all((x - px) ** 2 + (y - py) ** 2 >= 0.10 ** 2 for px, py in pts):
            pts.append((float(x), float(y)))
            if len(pts) == n:
                break
    return table, pts


def add_objects(text: str, table: str, pts, types) -> str:
    """元の bddl に追加物体を書き足す(LIBERO-plus の _add_ と同じ書式)。"""
    reg, objs, inits = [], collections.defaultdict(list), []
    for k, ((x, y), ty) in enumerate(zip(pts, types), 1):
        rn = f"add_object_region_{k}"
        reg.append(f"      ({rn}\n          (:target {table})\n          (:ranges (\n"
                   f"              ({x - 5e-7} {y - 5e-7} {x + 5e-7} {y + 5e-7})\n            )\n          )\n"
                   f"          (:yaw_rotation (\n              (0.0 0.0)\n            )\n          )\n      )\n")
        inst = f"{ty}_{len(objs[ty]) + 1}"
        objs[ty].append(inst)
        inits.append(f"    (On {inst} {table}_{rn})\n")
    head, rest = text.split("(:fixtures", 1)
    cut = head.rstrip().rfind(")")                     # (:regions ...) を閉じる括弧の直前に足す
    head = head[:cut] + "".join(reg) + head[cut:]
    text = head + "(:fixtures" + rest
    obj_lines = "".join(f"    {' '.join(v)} - {t}\n" for t, v in objs.items())
    text = text.replace("(:objects\n", "(:objects\n" + obj_lines, 1)
    text = text.replace("(:init\n", "(:init\n" + "".join(inits), 1)
    return text


def merge_state(src_sim, src_state, dst_sim) -> None:
    """src(元のタスク)の状態を dst(追加物体つき)へ関節名で移す。追加物体の関節は dst の値のまま。"""
    src_sim.set_state_from_flattened(np.asarray(src_state, np.float64))
    src_sim.forward()
    dst_names = set(dst_sim.model.joint_names)
    for j in src_sim.model.joint_names:
        if j in dst_names:
            dst_sim.data.set_joint_qpos(j, src_sim.data.get_joint_qpos(j))
            dst_sim.data.set_joint_qvel(j, src_sim.data.get_joint_qvel(j))
    dst_sim.forward()


def make_env(bddl: Path):
    from libero.libero.envs import OffScreenRenderEnv
    return OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128)


def settle(env, added: list, max_steps: int = 150, min_steps: int = 30) -> dict:
    """★ reset は追加物体を卓の約 22cm 上に生成する(09/29 実測: z 1.16 → 着地 0.94)。着地して止まるまで回す。
    着地前の状態を init にすると、公式の 10 step 後基準の時点でまだ落下中で必ず衝突になる。戻り値は生成時の z。"""
    z = np.zeros(env.robots[0].action_dim)
    js = [a + "_joint0" for a in added if (a + "_joint0") in env.sim.model.joint_names]
    z_spawn = {j: float(env.sim.data.get_joint_qpos(j)[2]) for j in js}
    for t in range(max_steps):
        env.step(z)
        if t >= min_steps and all(np.max(np.abs(env.sim.data.get_joint_qvel(j))) < 1e-3 for j in js):
            break
    return z_spawn


def settle_check(env, interest: set, added: list, steps: int = 60, z_spawn: dict | None = None):
    z = np.zeros(env.robots[0].action_dim)
    for _ in range(10):
        obs, _, _, _ = env.step(z)
    # 卓から落ちた(生成位置から 0.30m 以上下がった)追加物体
    fell = [j[:-7] for j, z0 in (z_spawn or {}).items() if env.sim.data.get_joint_qpos(j)[2] < z0 - 0.30]
    p0 = {q[:-4]: np.asarray(obs[q]).copy() for q in obs
          if q.endswith("_pos") and not q.startswith("robot0") and not q.endswith("_to_robot0_eef_pos")
          and q[:-4] not in interest}
    worst, wobj = 0.0, ""
    for _ in range(steps):
        obs, _, _, _ = env.step(z)
        for q, v in p0.items():
            d = float(np.sum(np.abs(np.asarray(obs[q + "_pos"]) - v)))
            if d > worst:
                worst, wobj = d, q
    return obs, worst, wobj, fell


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_90x")
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc_l90.json"))
    ap.add_argument("--skip-base", default=str(R / "work/evalcfg/l90_unsolvable_base.txt"))
    ap.add_argument("--k", type=int, default=4, help="基タスクごとの変種数")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20260929)
    ap.add_argument("--png", default="")
    a = ap.parse_args()
    import torch
    sys.path.insert(0, str(R))
    from pipeline.environment import parse_obj_of_interest

    rng = random.Random(a.seed)
    types = new_object_types()
    print(f"追加物体の型 {len(types)}: {types}")
    tc = json.load(open(a.tc)); items = tc[a.suite]
    skip = {l.strip() for l in open(a.skip_base) if l.strip()} if Path(a.skip_base).exists() else set()
    bases = [t["name"] for t in items if t["category"] == "Clean" and t["name"] not in skip]
    if a.limit:
        bases = bases[: a.limit]
    bdir = LP / "bddl_files" / a.suite
    idir = LP / "init_files" / "libero_newobj" / a.suite
    idir.mkdir(parents=True, exist_ok=True)
    if a.png:
        Path(a.png).mkdir(parents=True, exist_ok=True)
    made, fails = [], collections.Counter()
    for bi, base in enumerate(bases, 1):
        text = (bdir / f"{base}.bddl").read_text()
        init0 = np.asarray(torch.load(LP / "init_files" / a.suite / f"{base}.pruned_init", weights_only=False))[0]
        benv = make_env(bdir / f"{base}.bddl")
        interest = set(parse_obj_of_interest(str(bdir / f"{base}.bddl")))
        for k in range(1, a.k + 1):
            name = f"{base}_add_{k}"
            ok = False
            for t in range(a.tries):
                n = rng.randint(1, 5)
                table, pts = pick_points(text, n, rng)
                if not pts:
                    fails["置き場所なし"] += 1; break
                tys = [rng.choice(types) for _ in pts]
                vt = add_objects(text, table, pts, tys)
                (bdir / f"{name}.bddl").write_text(vt)
                try:
                    venv = make_env(bdir / f"{name}.bddl")
                    venv.reset()
                    merge_state(benv.sim, init0, venv.sim)
                    added = [l for l in re.findall(r"\(On (\w+) \w+_add_object_region_\d+\)", vt)]
                    z_spawn = settle(venv, added)                       # 追加物体を着地させてから
                    state = venv.sim.get_state().flatten().copy()       # その状態を init にする
                    venv.reset(); venv.sim.set_state_from_flattened(state); venv.sim.forward()   # 公式と同じ入り方で検査
                    obs, worst, wobj, fell = settle_check(venv, interest, added, z_spawn=z_spawn)
                    if a.png and k == 1 and t == 0:
                        from PIL import Image
                        Image.fromarray(np.asarray(obs["agentview_image"])[::-1]).save(Path(a.png) / f"{base[:60]}.png")
                    venv.close()
                except Exception as e:
                    fails[f"env: {type(e).__name__}"] += 1
                    print(f"  ★ {name} env 失敗 {type(e).__name__}: {str(e)[:100]}", flush=True)
                    continue
                if fell or worst > 1e-3:
                    fails["落下" if fell else "静止で 1mm 超"] += 1
                    print(f"  × {name} 試行{t+1} n={n} {'落下 ' + ','.join(fell) if fell else f'{1000*worst:.2f}mm {wobj}'}", flush=True)
                    continue
                torch.save(state, idir / f"{name}.pruned_init")
                made.append(name); ok = True
                print(f"[{bi}/{len(bases)}] ○ {name[-70:]} n={n} {tys}", flush=True)
                break
            if not ok:
                (bdir / f"{name}.bddl").unlink(missing_ok=True)
        benv.close()
    items = [t for t in items if t["category"] != "Objects Layout"] + [{"name": n, "category": "Objects Layout"} for n in made]
    tc[a.suite] = items
    json.dump(tc, open(a.tc, "w"), indent=0)
    print(f"\nOL 変種 {len(made)} 個を作成 → {a.tc}  失敗の内訳: {dict(fails)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
