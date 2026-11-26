#!/usr/bin/env python3
"""quarantine の計画(.plan.csv)を監査(pool_audit_2026-09-29.json)と突き合わせる(2026-09-29)。

計画はファイル単位、監査は採用エピソード単位で数えている。計画に載ったファイルの meta だけを読み、
理由 × プール別に採用エピソードを足して監査の数と並べる。一致すれば「読めずに黙って残ったファイル」は無い。
  servo       ↔ 監査 servo(speed≠1)
  ruler_leak  ↔ 監査 leak
  ol_moved_prefix ↔ 監査 ol_level_moved(修正前プールのみ)
  over300 / over300_split ↔ 監査 steps_gt300
servo / 物差し漏れが先に取られたファイルの中の 300 step 超は over300 側に出ないので、over300 は「計画 ≤ 監査」で読む。
"""
import collections
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "work"))
from quarantine_pools import TOK, STEP_LIMIT, read_plan  # noqa: E402

PLAN = R / "records/2026-09-29/unused_moves.plan.csv"
AUDIT = R / "work/evalcfg/pool_audit_2026-09-29.json"
AUDIT_KEY = {"servo": "servo", "ruler_leak": "leak", "ol_moved_prefix": "ol_level_moved", "over300": "steps_gt300"}


def meta(where, src):
    if where == "local":
        return json.loads(str(np.load(R / src, allow_pickle=True)["meta"]))
    from huggingface_hub import HfFileSystem
    repo = where.split(":", 1)[1]
    fs = HfFileSystem(token=TOK[repo].read_text().strip())
    for k in range(3):
        try:
            with fs.open(f"datasets/{repo}/{src}", "rb", block_size=256 * 1024) as fh:
                return json.loads(str(np.load(fh, allow_pickle=True)["meta"]))
        except Exception as ex:
            err = ex
    raise err


def acc(e):
    return bool(e.get("success")) and not e.get("collided")


def main():
    moves, splits = read_plan(PLAN)
    audit = json.load(open(AUDIT))
    # servo プールそのもの(pool_servo_*)と重複は監査に対応する数が無いので読まない(本数だけ出す)
    jobs = [(m[0], m[1], m[2], m[4].split(":")[0], None) for m in moves
            if m[2].endswith(".npz") and not m[1].startswith("pool_servo") and not m[4].startswith("duplicate_of")]
    jobs += [(sp[0], sp[1], sp[2], "over300", sp[4]) for sp in splits]
    whole_dirs = [m for m in moves if not m[2].endswith(".npz")]
    servo_pools = collections.Counter(m[1] for m in moves if m[1].startswith("pool_servo") and m[2].endswith(".npz"))
    print(f"計画: 移動 {len(moves)}(うちディレクトリごと {len(whole_dirs)})/ 分割 {len(splits)} → meta を読む {len(jobs)} 本", flush=True)
    if servo_pools:
        print("servo プールごと(ファイル数):", dict(servo_pools))

    def job(j):
        where, pool, src, why, idx = j
        try:
            m = meta(where, src)
        except Exception as ex:
            return j, None, repr(ex)[:120]
        eps = m.get("episodes", [])
        if why == "over300":
            n = sum(1 for i, e in enumerate(eps) if acc(e) and int(e.get("steps") or 0) > STEP_LIMIT
                    and (idx is None or i in idx))
        else:
            n = sum(1 for e in eps if acc(e))
        return j, n, None

    got = collections.Counter()
    errs = []
    with ThreadPoolExecutor(6) as ex:
        for k, (j, n, err) in enumerate(ex.map(job, jobs), 1):
            if err:
                errs.append((j[2], err))
            else:
                got[(j[1].split("/")[-1], j[3])] += n
            if k % 200 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    print(f"\n{'プール':28s} {'理由':16s} {'計画(採用ep)':>12s} {'監査':>8s}")
    pools = sorted({p for p, _ in got} | {p for p, v in audit.items()})
    for p in pools:
        for why, ak in AUDIT_KEY.items():
            a = audit.get(p, {}).get(ak)
            g = got.get((p, why), 0)
            if not g and not a:
                continue
            if why == "ol_moved_prefix" and p not in ("dpo_data", "pool_pi05", "pool_oft", "pool_t2boost"):
                a = f"({a})"   # 修正後プールの OL 移動型は正常。計画には出ない
            mark = "" if str(g) == str(a) else "  ←"
            print(f"{p:28s} {why:16s} {g:12d} {str(a):>8s}{mark}")
    dup = collections.Counter(m[1] for m in moves if m[4].startswith("duplicate_of"))
    if dup:
        print("\n重複(監査には無い項目。ファイル数):", dict(dup))
    if whole_dirs:
        print("ディレクトリごと:", [m[2] for m in whole_dirs])
    print(f"\n読めなかった: {len(errs)}", errs[:5])


def precedence():
    """監査との差が「1 ファイル 1 理由(servo → 物差し漏れ → OL 移動型 → 300 step 超)」の優先順だけで説明できるか。
    先に取られたファイルの中にある、後の理由の採用エピソードを数える。移動後に回すので dst → src の順に読む。"""
    from quarantine_pools import load_sets, OL_MOVED
    ruler, _ = load_sets()
    moves, _ = read_plan(PLAN)
    want = [m for m in moves if m[0].startswith("hf:") and (
        (m[1] in ("pool_fast_struct", "pool_fast_t12") and m[4] in ("servo", "ruler_leak")) or
        (m[1] in ("dpo_data", "pool_t2boost") and m[4] == "ruler_leak"))]
    print(f"読む {len(want)} 本", flush=True)

    def job(m):
        for p in (m[3], m[2]):
            try:
                return m, meta(m[0], p), None
            except Exception as ex:
                err = repr(ex)[:120]
        return m, None, err

    inside = collections.Counter()
    errs = []
    with ThreadPoolExecutor(6) as ex:
        for k, (m, mt, err) in enumerate(ex.map(job, want), 1):
            if err:
                errs.append((m[2], err)); continue
            tid = mt.get("task_id", "")
            ol = mt.get("category") == "Objects Layout" and bool(OL_MOVED.search(tid))
            for e in mt.get("episodes", []):
                if not acc(e):
                    continue
                if int(e.get("steps") or 0) > STEP_LIMIT:
                    inside[(m[1], m[4], "over300")] += 1
                if m[4] == "servo" and tid in ruler:
                    inside[(m[1], m[4], "ruler_leak")] += 1
                if m[4] == "ruler_leak" and ol:
                    inside[(m[1], m[4], "ol_moved_prefix")] += 1
            if k % 200 == 0:
                print(f"  {k}/{len(want)}", flush=True)
    for k, n in sorted(inside.items()):
        print(f"  {k[0]:20s} {k[1]:11s} として移るファイルの中の {k[2]:16s} {n:6d}")
    print(f"読めなかった: {len(errs)}", errs[:3])


if __name__ == "__main__":
    precedence() if "--precedence" in sys.argv else main()
