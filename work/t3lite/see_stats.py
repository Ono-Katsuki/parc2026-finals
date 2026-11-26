#!/usr/bin/env python3
"""★ 11/06 「見て次を答える」Qwen のラベルの点検(提出物ではない)。mix の手本から開閉の事象を取り、課題数・事象数・手先の回転を数える。"""
import glob, json, os, re, hashlib
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation as Rt
fs = sorted(glob.glob("work/t3lite/mix/*/*.npz"))
print("手本", len(fs), Counter(f.split("/")[3] for f in fs))
tasks = Counter(); srcs = Counter(); evs = Counter(); first_kind = Counter(); offz = []; yaw = []; dist = []; lens = []; flick = 0; noinstr = 0
for f in fs:
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); s = z["state_0"]; a = z["action_0"]
    tasks[m["task_id"]] += 1; srcs[m.get("source") or m["task_id"]] += 1; lens.append(len(a)); noinstr += not m.get("instruction")
    g = np.where(a[:, 6] > 0, 1, -1); ch = np.where(np.diff(g))[0] + 1
    # 3 step 未満で戻る開閉は揺れ
    keep = [c for i, c in enumerate(ch) if not ((i + 1 < len(ch) and ch[i + 1] - c < 3) or (i > 0 and c - ch[i - 1] < 3))]
    flick += len(ch) - len(keep); evs[len(keep)] += 1
    if keep: first_kind["close" if g[keep[0]] > 0 else "open"] += 1
    q0 = Rt.from_quat(s[:, 3:7]); prev = 0
    for c in keep:
        rel = (q0[c] * q0[prev].inv()).as_rotvec(); yaw.append(np.degrees(rel[2])); offz.append(np.degrees(np.linalg.norm(rel[:2]))); dist.append(np.linalg.norm(s[c, :3] - s[prev, :3]) * 100); prev = c
pc = lambda v: np.round(np.percentile(v, [10, 50, 90, 99]), 1).tolist()
print("課題", len(tasks), "元", len(srcs), "1 課題の本数 中央", int(np.median(list(tasks.values()))), "指示なし", noinstr)
print("事象の数", sorted(evs.items()), "最初", first_kind, "揺れ", flick)
print("長さ", pc(lens)); print("区間の移動 cm", pc(dist)); print("区間の z 回り 度", pc(yaw)); print("区間の z 以外の回転 度", pc(offz))
