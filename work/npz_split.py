#!/usr/bin/env python3
"""プールの npz を「残すエピソード」と「外すエピソード」の 2 ファイルに分ける(2026-09-29)。

1 ファイル = 1 タスク × 複数エピソード。エピソード単位の不良品(300 step 超など)を外すには割るしかない。
キーは 2 種類: `meta`(JSON。episodes の配列を持つ)と、`<名前>_<エピソード番号>` の列(front_i / wrist_i /
state_i / action_i / initstate_i など)。外す側・残す側それぞれで番号を 0 から振り直し、meta.episodes も分ける。
画像の形式(uint8 の塊 / dtype=object)はそのまま運ぶ。
"""
import json
import re
from pathlib import Path

import numpy as np

_EP = re.compile(r"^(.+)_(\d+)$")


def split_npz(src, move_idx: set[int]):
    """src(パスかファイル)を読み、(残す payload, 外す payload) を返す。どちらかが空なら None。"""
    z = np.load(src, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    eps = meta.get("episodes", [])
    per = {}      # 番号 → {接頭辞: 配列}
    glob = {}
    for k in z.files:
        if k == "meta":
            continue
        m = _EP.match(k)
        if m and int(m.group(2)) < len(eps):
            per.setdefault(int(m.group(2)), {})[m.group(1)] = z[k]
        else:
            glob[k] = z[k]

    def build(idxs):
        if not idxs:
            return None
        mm = dict(meta)
        new_eps = []
        pay = dict(glob)
        for j, i in enumerate(idxs):
            e = dict(eps[i])
            if "ep" in e:
                e["ep"] = j
            new_eps.append(e)
            for pre, arr in per.get(i, {}).items():
                pay[f"{pre}_{j}"] = arr
        mm["episodes"] = new_eps
        pay["meta"] = json.dumps(mm)
        return pay

    keep = [i for i in range(len(eps)) if i not in move_idx]
    move = [i for i in range(len(eps)) if i in move_idx]
    return build(keep), build(move)


def save(pay, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **pay)
    tmp.rename(path)


def over_steps(src, limit=300) -> set[int]:
    """steps が limit を超えるエピソード番号(成否を問わない)。"""
    z = np.load(src, allow_pickle=True)
    m = json.loads(str(z["meta"]))
    out = set()
    for i, e in enumerate(m.get("episodes", [])):
        n = e.get("steps")
        if n is None and f"action_{i}" in z.files:
            n = len(z[f"action_{i}"])
        if n is not None and int(n) > limit:
            out.add(i)
    return out
