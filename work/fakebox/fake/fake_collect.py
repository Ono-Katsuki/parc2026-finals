import os, sys, json, numpy as np, urllib.request
n_ep = int(sys.argv[1]); nt = int(sys.argv[2]); served = urllib.request.urlopen(os.environ["PARC_POLICY_URL"]).read().decode()
out = os.environ["PARC_OUT"]; os.makedirs(out, exist_ok=True)
tasks = [l.strip() for l in open(os.environ["PARC_TASKS"]) if l.strip()][:nt]
# ★ 09/30: 本物と同じく、カテゴリは PARC_TC(tc.json / tc_l90.json)から、ファイル名は長い id を切ってハッシュを付ける(以前は "X" と
#   先頭 80 字で、ノイズの変種が同じ名前にぶつかって本数が欠け、トラック別の集計の LIBERO-90 の列が空になった)
import hashlib
_tc = json.load(open(os.environ["PARC_TC"])) if os.environ.get("PARC_TC") else {}
CAT = {it["name"]: it["category"] for items in _tc.values() for it in items}
fname = lambda t: t if len(t) <= 100 else t[:80] + "_" + hashlib.sha1(t.encode()).hexdigest()[:8]
for t in tasks:
    np.savez(f"{out}/{fname(t)}.npz", meta=json.dumps({"task_id": t, "category": CAT.get(t, "X"), "episodes": [{"seed": 200 + k, "success": (hash((t, served, k)) % 3 != 0), "collided": False} for k in range(n_ep)]}))
open(f"{out}/SERVED", "w").write(served); print(f"完了: {len(tasks)} タスク(モデル {served})")
