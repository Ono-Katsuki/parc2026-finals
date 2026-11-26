"""失敗の要因分類(10/02)。ep_features.json → 失敗 1 本ずつに「何があれば解けたか」の札を付ける。
札の順: 構造(誰も解けない基タスク) → 達成したが接触 → 別の物を運んだ(≥30cm) → 物を倒した・押した(3〜30cm) → 時間切れの中身
(掴みに行かない: 固まる/迷走、違う場所で掴む(成功時の掴み位置から 8cm 超)、掴み直しの繰り返し、運んだが置けない、持ち上がらない)。"""
import json, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
E = json.load(open(R / "work/analysis_1002/ep_features.json"))
# 誰も解けない基タスク(R1 + π で 3% 未満、40 本以上)
bs = defaultdict(lambda: [0, 0])
for e in E: bs[e["base"]][0] += 1; bs[e["base"]][1] += e["succ"]
UNSOLV = {b for b, (n, s) in bs.items() if n >= 40 and s / n < 0.03}
# 掴み位置の基準: 同じ task の成功(両モデル)。無ければ同じ基タスクの Objects Layout 以外の成功
ref_t = defaultdict(list); ref_b = defaultdict(list)
for e in E:
    if e["succ"] and e["ee_close"] is not None:
        ref_t[e["task"]].append(e["ee_close"])
        if e["cat"] != "Objects Layout": ref_b[e["base"]].append(e["ee_close"])
def ref_of(e):
    for pts in (ref_t.get(e["task"]), ref_b.get(e["base"]) if e["cat"] != "Objects Layout" else None):
        if pts and len(pts) >= 2:
            P = np.array(pts); c = np.median(P, axis=0)
            if np.median(np.linalg.norm(P[:, :2] - c[:2], axis=1)) <= 0.04:
                return c
    return None
def label(e):
    if e["succ"]: return None
    if e["base"] in UNSOLV: return "構造: 誰も解けない基タスク"
    done = e["steps"] < e["max_steps"]
    if e["coll"] and done: return "器用さ: 達成したが接触"
    if e["coll"] and e["disp"] >= 0.30: return "対象: 別の物を運んだ"
    if e["coll"] and e["disp"] >= 0.03: return "器用さ: 物を倒した・押した"
    if e["n_close"] == 0:
        return "迷い: 掴みに行かず固まる" if e["still_max"] >= 100 else "迷い: 掴みに行かず迷走"
    c = ref_of(e)
    if c is not None and np.linalg.norm(np.array(e["ee_close"][:2]) - c[:2]) > 0.08: return "対象: 違う場所で掴む"
    if e["n_close"] >= 3: return "器用さ: 掴み直しの繰り返し"
    if e["lift"] >= 0.05: return "器用さ: 運んだが置けない"
    return "器用さ: 掴んだが持ち上がらない"
for e in E: e["lab"] = label(e)
json.dump([{k: e[k] for k in ("who", "task", "cat", "base", "file", "ep", "succ", "lab")} for e in E], open(R / "work/analysis_1002/ep_labels.json", "w"))
T2 = {"Camera Viewpoints", "Objects Layout", "Robot Initial States", "Sensor Noise"}
CATS = ["Camera Viewpoints", "Objects Layout", "Robot Initial States", "Sensor Noise", "Light Conditions", "Background Textures", "Language Instructions"]
LABS = sorted({e["lab"] for e in E if e["lab"]}, key=lambda s: (s.split(":")[0], s))
for who in ["R1", "pi"]:
    F = [e for e in E if e["who"] == who and not e["succ"]]; n_all = sum(e["who"] == who for e in E)
    print(f"\n== {who}: 全 {n_all} 本、失敗 {len(F)} 本({100*len(F)/n_all:.1f}%)。誰も解けない基タスク {len(UNSOLV)} 個")
    hdr = f"{'札':28s}{'全体':>11s}" + "".join(f"{c[:6]:>8s}" for c in CATS)
    print(hdr)
    for lab in LABS:
        row = [e for e in F if e["lab"] == lab]
        if not row: continue
        cc = Counter(e["cat"] for e in row)
        print(f"{lab:28s}{len(row):6d}({100*len(row)/len(F):3.0f}%)" + "".join(f"{cc[c]:8d}" for c in CATS))
    big = Counter(e["lab"].split(":")[0] for e in F)
    print("  大分類:", "  ".join(f"{k} {v}({100*v/len(F):.0f}%)" for k, v in big.most_common()))
    F2 = [e for e in F if e["cat"] in T2]; big2 = Counter(e["lab"].split(":")[0] for e in F2)
    print(f"  T2 の 4 カテゴリ(失敗 {len(F2)}):", "  ".join(f"{k} {v}({100*v/len(F2):.0f}%)" for k, v in big2.most_common()))
print("\n誰も解けない基タスク:", sorted(b[:60] for b in UNSOLV))
