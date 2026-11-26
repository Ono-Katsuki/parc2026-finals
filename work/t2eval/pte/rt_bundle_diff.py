#!/usr/bin/env python3
"""★ 11/20 Pod へ送る束(rt_smooth.py export)を 2 つ比べる。先に送った束で撮り直し済みの出力を、後の束でそのまま使えるかを確かめる。
   collect_dpo.py は出力のある task_id を飛ばすので、同じ task_id で行動列が変わった本は Pod の出力を消してから再生する必要がある。
   usage: rt_bundle_diff.py <前の束 dir> <後の束 dir> [変わった task_id を書く txt]"""
import hashlib, json, sys
from pathlib import Path

import numpy as np


def load(d):
    d = Path(d); rep = json.load(open(d / "replay.json")); back = json.load(open(d / "orig.json")); out = {}
    for tid, (src, _) in rep.items():
        a = np.asarray(np.load(d / src, allow_pickle=True)["action_0"], np.float32)
        out[tid] = (hashlib.sha1(a.tobytes()).hexdigest()[:12], back[tid], len(a))
    return out


def main():
    A, B = load(sys.argv[1]), load(sys.argv[2])
    same = [t for t in A if t in B and A[t][0] == B[t][0]]; chg = [t for t in A if t in B and A[t][0] != B[t][0]]
    gone = [t for t in A if t not in B]; new = [t for t in B if t not in A]
    ren = [t for t in same if A[t][1] != B[t][1]]
    print(f"前 {len(A)} 本・後 {len(B)} 本: 同じ行動列 {len(same)}・行動列が変わった {len(chg)}・後の束に無い {len(gone)}・足された {len(new)}・元の名前の対応が違う {len(ren)}")
    if len(sys.argv) > 3: Path(sys.argv[3]).write_text("".join(t + "\n" for t in chg))
    print("RT_BUNDLE_DIFF_DONE")


if __name__ == "__main__":
    main()
