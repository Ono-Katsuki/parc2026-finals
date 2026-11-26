#!/usr/bin/env python
"""★ 10/05 先生を 40 基タスク全部に広げる前の棚卸し(ユーザーの指示)。
基タスクごとに: 系統・目標の述語(objpos の goal)・R1 の失敗(衝突 / 時間切れ)・再生が一致した失敗(ok)・いまの DPO の組の元エピソード数・人手デモ。"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "oft_gpu"))
from rp_pick_tasks import base_of  # noqa: E402
POOLS = ["pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_deep"]
UNSOLV = [l.strip() for l in open(R / "work/evalcfg/unsolvable_base.txt") if l.strip()]
stems = sorted(p.stem for p in (R / "work/pool_human_lp40").glob("*.npz"))


def family(tid):
    if tid.split("_")[0] in ("KITCHEN", "LIVING", "STUDY"): return "libero_10"
    if "basket" in tid: return "object"
    if tid.startswith("pick_up_the_black_bowl"): return "spatial"
    return "goal"


def stem_of(tid):
    c = [s for s in stems if tid == s or tid.startswith(s + "_")]
    return max(c, key=len) if c else None


fails = defaultdict(Counter); goals = {}
for pool in POOLS:
    for f in (R / "work" / pool).glob("*.npz"):
        if f.name.endswith(".objpos.npz"): continue
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"].item()))
        except Exception:
            continue
        s = stem_of(m["task_id"])
        if s is None: continue
        side = R / "work" / (pool + "_objpos") / (f.stem + ".objpos.npz")
        ms = json.loads(str(np.load(side, allow_pickle=True)["meta"].item())) if side.exists() else None
        if ms and s not in goals:
            goals[s] = ms.get("goal")
        for i, e in enumerate(m["episodes"]):
            if e.get("success"): continue
            kind = "衝突" if e.get("collided") else "時間切れ"
            fails[s][kind] += 1
            if ms and ms["episodes"][i].get("ok"):
                fails[s]["ok"] += 1
P = json.load(open(R / "work/dpo_pairs/teacher_pairs_path.json"))
have = defaultdict(set)
for p in P:
    z = p.get("src", p["l"][:3])
    have[None].add(tuple(z))
src_task = {}
for p in P:
    key = tuple(p.get("src", p["l"][:3]))
    if key in src_task: continue
    f = R / "work" / key[0] / key[1]
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"].item()))
    src_task[key] = stem_of(m["task_id"])
cov = Counter(src_task.values())
print(f"| 基タスク | 系統 | 目標 | R1 の失敗(衝突/時間切れ) | 再生 ok | 手本の元 |")
print("|---|---|---|---|---|---|")
tot = Counter()
for s in sorted(stems, key=lambda x: (family(x), x)):
    g = goals.get(s); gs = " + ".join(f"{p[0]}({','.join(p[1:])})" for p in g) if g else "?"
    c = fails[s]; un = "★解けない" if s in UNSOLV else ""
    print(f"| {s[:70]} {un} | {family(s)} | {gs[:70]} | {c['衝突']}/{c['時間切れ']} | {c['ok']} | {cov.get(s, 0)} |")
    tot["fail"] += c["衝突"] + c["時間切れ"]; tot["ok"] += c["ok"]; tot["cov"] += cov.get(s, 0)
print(f"\n計: 失敗 {tot['fail']}・再生 ok {tot['ok']}・手本の元 {tot['cov']}")
