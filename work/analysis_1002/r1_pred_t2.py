"""収集ログのセル(カテゴリ×基タスク)成功率から、物差し t2 の期待値を出して実測と比べる(10/02)。
R1 = f5rep 27k(収集は Mac MPS、t2 実測は Runpod)。π = finals_pi(収集も t2 実測も Mac)。"""
import json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "oft_gpu"))
from rp_pick_tasks import base_of
fold = lambda t: re.sub(r"_moved$", "", base_of(t))
rows = json.load(open(R / "work/analysis_1002/collect_rows.json"))
outc = json.load(open(R / "work/analysis_1002/outcomes_all.json"))
# π base の Mac t2(npz の meta)
pi_t2 = []
for f in sorted((R / "work/pi_full_eval/eval_base_t2").glob("*.npz")):
    d = np.load(f, allow_pickle=True); m = json.loads(str(d["meta"]))
    for e in m["episodes"]:
        pi_t2.append({"task": m["task_id"], "cat": m["category"], "succ": e["success"], "col": e["collided"], "steps": e["steps"], "hash": m.get("model_sha256_head")})
print("π base t2 hash", {r["hash"] for r in pi_t2}, "n", len(pi_t2), "succ", sum(r["succ"] for r in pi_t2), "col", sum(r["col"] for r in pi_t2))
rng = np.random.default_rng(0)
def pred(coll_rows, t2_rows, label):
    cell = defaultdict(list); cat = defaultdict(list)
    for r in coll_rows:
        cell[(r["cat"], r["base"])].append(r); cat[r["cat"]].append(r)
    keys = [(r["cat"], fold(r["task"])) for r in t2_rows]
    fb = sum(len(cell.get(k, [])) < 8 for k in keys)
    def est(cell_, cat_):
        ps = []; pc = []
        for k in keys:
            rs = cell_.get(k) if len(cell_.get(k, [])) >= 8 else cat_[k[0]]
            ps.append(np.mean([x["succ"] for x in rs])); pc.append(np.mean([x["coll"] for x in rs]))
        return sum(ps), sum(pc)
    s, c = est(cell, cat)
    # ブートストラップ: セル内でタスク単位に引き直す
    bs = []
    by_task = defaultdict(lambda: defaultdict(list))
    for r in coll_rows: by_task[(r["cat"], r["base"])][r["task"]].append(r)
    need = set(keys) | {k for k in cell}
    for _ in range(300):
        cell_b = {}
        for k in set(keys):
            ts = list(by_task.get(k, {}).values())
            if len(ts) == 0: continue
            pick = rng.integers(0, len(ts), len(ts)); cell_b[k] = [x for i in pick for x in ts[i]]
        bs.append(est(cell_b, cat)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    obs_s = sum(r["succ"] for r in t2_rows); obs_c = sum(r.get("col", r.get("coll")) for r in t2_rows)
    print(f"{label}: 期待 成功 {s:5.1f} (95% {lo:.0f}〜{hi:.0f}) 衝突 {c:5.1f} | 実測 成功 {obs_s} 衝突 {obs_c} | セル不足で代替 {fb}/{len(keys)} ep")
    # カテゴリ別
    for ct in sorted(set(r["cat"] for r in t2_rows)):
        idx = [i for i, r in enumerate(t2_rows) if r["cat"] == ct]
        e = sum(np.mean([x["succ"] for x in (cell.get(keys[i]) if len(cell.get(keys[i], [])) >= 8 else cat[ct])]) for i in idx)
        o = sum(t2_rows[i]["succ"] for i in idx)
        print(f"     {ct:24s} 期待 {e:5.1f} 実測 {o:3d} / {len(idx)}")
r1_coll = [r for r in rows if r["hash"] == "dd89c1dd7a27f322"]
pi_coll = [r for r in rows if r["hash"] == "0b928efb7b08f18b"]
r1_t2 = [r for r in outc if r["eval"] == "f5rep27000_t2"]
pred(r1_coll, r1_t2, "R1 27k")
pred(pi_coll, pi_t2, "π base")
