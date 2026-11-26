"""10/04 work/eval_oracle/<name> を R1 の基準(work/evalcfg/ref_results/eval_r1sub_t2)とエピソード対応で比べる。
影(=2)なら全エピソードの steps・成否・max_disp が一致するはず(一致しなければ rc=1)。本物(=1)なら差し替えの効き。"""
import glob, json, sys
import numpy as np
name = sys.argv[1]
def load(d):
    out = {}
    for f in glob.glob(f"{d}/*.npz"):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"].item()))
        for e in m["episodes"]:
            out[(m["task_id"], e["seed"])] = (m["category"], e)
    return out
ref = load("work/evalcfg/ref_results/eval_r1sub_t2"); new = load(f"work/eval_oracle/{name}")
com = sorted(k for k in new if k in ref)
same = sum(1 for k in com if (ref[k][1]["steps"], ref[k][1]["success"], round(ref[k][1]["max_disp"], 9)) ==
           (new[k][1]["steps"], new[k][1]["success"], round(new[k][1]["max_disp"], 9)))
rs = sum(ref[k][1]["success"] for k in com); ns = sum(new[k][1]["success"] for k in com)
gain = [k for k in com if new[k][1]["success"] and not ref[k][1]["success"]]
lost = [k for k in com if ref[k][1]["success"] and not new[k][1]["success"]]
veto = sum(new[k][1].get("oracle_veto", 0) for k in com); vf = sum(new[k][1].get("oracle_veto_fail", 0) for k in com)
print(f"{name}: 対応 {len(com)} 本(新 {len(new)})、完全一致 {same}、成功 R1 {rs} → {ns}(得 {len(gain)} / 失 {len(lost)})、差し替え {veto}・避けきれず {vf}")
from collections import Counter
cg = Counter(new[k][0] for k in gain); cl = Counter(new[k][0] for k in lost)
if gain or lost: print("  得:", dict(cg), " 失:", dict(cl))
for k in lost[:6]: print("  失:", k[0][:70], k[1], "R1", ref[k][1]["steps"], "→", new[k][1]["steps"], "disp", round(new[k][1]["max_disp"], 4))
if "shadow" in name:
    for k in com:
        a, b = ref[k][1], new[k][1]
        if (a["steps"], a["success"], round(a["max_disp"], 9)) != (b["steps"], b["success"], round(b["max_disp"], 9)):
            print("  不一致:", k[0][:60], k[1], (a["steps"], a["success"], a["max_disp"]), (b["steps"], b["success"], b["max_disp"]))
    sys.exit(0 if same == len(com) and len(com) > 0 else 1)
