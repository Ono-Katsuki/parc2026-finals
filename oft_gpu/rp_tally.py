#!/usr/bin/env python3
"""Runpod 収集プール(collect_dpo.py 形式 npz)の集計。runpod_collect.sh の r08(進捗判定)と r09(報告)で使う。

    python oft_gpu/rp_tally.py --pool /workspace/parc/pools/pool_rp_oft_camera --cat "Camera Viewpoints" --brief
        → "succ eps files" の 3 整数だけを 1 行で出す(chain の while ループが読む)
    python oft_gpu/rp_tally.py --pool DIR [--pool DIR ...] --md out.md --json out.json
        → カテゴリ×教師×成功本数・種類数・jerk 中央値の表

成功 = meta.episodes[].success(collect_dpo.py が done ∧ 非衝突で立てる)。
時間切れ(steps >= max_steps)は成功に数えない(make_mix --leg bal の除外規則と同じ)。
"""
import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

STRIP = re.compile(r"_light_[^.]*|_table_\d+|_tb_\d+|_add_\d+|_language_\d+"
                   r"|_level\d+_sample\d+|_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$"
                   r"|_noise_\d+$")
PERT = [re.compile(r"(_noise_\d+)$"), re.compile(r"(_add_\d+|_level\d+_sample\d+)"),
        re.compile(r"(_view_[\d_]+_initstate_\d+)")]


def pert_of(tid: str) -> str:
    for rx in PERT:
        m = rx.search(tid)
        if m:
            return m.group(1)
    return ""


def scan(pool: Path, cat: str | None):
    s = {"pool": pool.name, "files": 0, "eps": 0, "succ": 0, "collided": 0, "timeout": 0,
         "bases": set(), "perts": set(), "succ_bases": set(), "jerk": [], "steps": [],
         "model": Counter(), "unreadable": 0, "proto": Counter()}
    for f in sorted(pool.glob("*.npz")):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            s["unreadable"] += 1
            continue
        if cat and m.get("category") != cat:
            continue
        s["files"] += 1
        tid = m["task_id"]
        s["bases"].add(STRIP.sub("", tid)); s["perts"].add(pert_of(tid))
        s["model"][m.get("model_sha256_head") or m.get("model_id") or "?"] += 1
        s["proto"][m.get("policy_proto", "")] += 1
        mx = int(m.get("max_steps") or 300)
        for e in m.get("episodes", []):
            s["eps"] += 1
            if e.get("collided"):
                s["collided"] += 1
            if int(e.get("steps", 0)) >= mx:
                s["timeout"] += 1
            if e.get("success") and int(e.get("steps", 0)) < mx:
                s["succ"] += 1
                s["succ_bases"].add(STRIP.sub("", tid))
                j = e.get("jerk")
                if isinstance(j, (int, float)) and j == j:
                    s["jerk"].append(float(j))
                s["steps"].append(int(e.get("steps", 0)))
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", action="append", required=True)
    ap.add_argument("--cat", default=None, help="このカテゴリの npz だけ数える(省略=全部)")
    ap.add_argument("--brief", action="store_true", help="'succ eps files' だけ出す")
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows = []
    for p in a.pool:
        pp = Path(p)
        if not pp.is_dir():
            rows.append({"pool": pp.name, "files": 0, "eps": 0, "succ": 0, "missing": True})
            continue
        rows.append(scan(pp, a.cat))
    if a.brief:
        r = rows[0]
        print(r["succ"], r["eps"], r["files"])
        return 0
    lines = ["# Runpod 収集の集計", "",
             "| プール | ファイル | エピソード | 成功(∧非時間切れ) | 成功率 | 衝突 | 時間切れ | 基タスク種(成功) | 摂動id種 | jerk中央 | steps中央 | モデル |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = []
    for r in rows:
        if r.get("missing"):
            lines.append(f"| {r['pool']} | (無し) | | | | | | | | | | |")
            out.append({"pool": r["pool"], "missing": True}); continue
        rate = r["succ"] / r["eps"] * 100 if r["eps"] else 0.0
        jm = statistics.median(r["jerk"]) if r["jerk"] else float("nan")
        sm = statistics.median(r["steps"]) if r["steps"] else 0
        models = ",".join(f"{k}:{v}" for k, v in r["model"].most_common(3))
        lines.append(f"| {r['pool']} | {r['files']} | {r['eps']} | {r['succ']} | {rate:.1f}% | {r['collided']} | "
                     f"{r['timeout']} | {len(r['succ_bases'])}/{len(r['bases'])} | {len(r['perts'])} | "
                     f"{jm:.0f} | {sm:.0f} | {models} |")
        out.append({k: (sorted(v) if isinstance(v, set) else v) for k, v in r.items()
                    if k not in ("jerk", "steps", "model", "proto")} |
                   {"rate": rate, "jerk_median": jm, "steps_median": sm, "models": dict(r["model"]),
                    "proto": dict(r["proto"])})
        if r["unreadable"]:
            lines.append(f"|   ★ 読めない npz {r['unreadable']} 件 | | | | | | | | | | | |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.md:
        Path(a.md).write_text(text)
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
