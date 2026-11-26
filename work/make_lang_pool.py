#!/usr/bin/env python3
"""Language Instructions の補充プールを作る（work/pool_lp の clean × LIBERO-plus の言い換え文）。

    ./venv/bin/python work/make_lang_pool.py --dry
    ./venv/bin/python work/make_lang_pool.py --workers 2

## 何をするか
`work/pool_lp/*_lp_clean.npz`（Sylvest/libero_plus_lerobot の人手デモ、元タスク 40）の
エピソードを、LIBERO-plus の言語摂動 bddl
    ~/dev/LIBERO-plus/libero/libero/bddl_files/<suite>/<stem>_language_<k>.bddl  の (:language ...)
の言い換え文に**指示文だけ差し替えて**複製する。画像・行動・状態には触らない。

## 出力形式（v15 npz、1 ファイル = 1 エピソード）
プールの loader（work/dpo_data_loader.load_episodes）は **instruction をファイル単位**で持つので、
エピソードごとに違う言い換えを付けるには (元タスク, 言い換え k) ごとに 1 npz にする。
    task_id     lp_<stem>_lang_<k>      ← `_lang` を付ける（元 clean は lp_<stem>_clean）
    category    "Language Instructions"
    instruction 言い換え文
    meta        src_task / suite / src_instruction / lang_bddl / src_clean_file を残す
    episodes[0] lerobot_episode_index / src_ep_idx（元 npz 内の何本目か）を残す
元タスクの i 本目（lerobot_episode_index 昇順）に k=i+1 番目の言い換え（重複除去後）を割り当てる。
既定 --per-task 40 → 40 タスク × 40 = 約 1,600 本（clean が 40 本未満のタスクはある分だけ）。

## 上限
--per-task 40 は本数の上限であると同時に **言い換えの種類数の上限**でもある（1 本 1 種類）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
BDDL = Path(os.environ.get("PARC_LIBERO_PLUS",
                           str(Path.home() / "dev/LIBERO-plus"))) / "libero/libero/bddl_files"
LANG_RE = re.compile(r"\(:language\s+(.*?)\)\s*$", re.S)
CATEGORY = "Language Instructions"


def read_language(bddl: Path) -> str:
    for line in bddl.read_text().splitlines():
        m = LANG_RE.search(line)
        if m:
            return " ".join(m.group(1).split())
    raise ValueError(f":language が無い: {bddl}")


def paraphrases(suite: str, stem: str, original: str) -> list[tuple[int, str]]:
    """(k, 文) を k 昇順で。元の指示文と同じもの・重複は除く。"""
    out, seen = [], {original.strip().lower()}
    files = sorted((BDDL / suite).glob(f"{stem}_language_*.bddl"),
                   key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    for p in files:
        k = int(p.stem.rsplit("_", 1)[1])
        s = read_language(p)
        key = s.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((k, s))
    return out


def plan_one(clean_npz: Path, per_task: int) -> dict:
    d = np.load(clean_npz, allow_pickle=True)
    m = json.loads(str(d["meta"]))
    stem, suite = m["src_task"], m["suite"]
    eps = sorted(range(len(m["episodes"])),
                 key=lambda i: m["episodes"][i].get("lerobot_episode_index", m["episodes"][i]["seed"]))
    eps = [i for i in eps if m["episodes"][i]["success"] and not m["episodes"][i]["collided"]]
    para = paraphrases(suite, stem, m["instruction"])
    n = min(per_task, len(eps), len(para))
    return {"file": str(clean_npz), "stem": stem, "suite": suite, "instruction": m["instruction"],
            "n_clean": len(eps), "n_para": len(para), "n": n,
            "pairs": [(eps[i], para[i][0], para[i][1]) for i in range(n)], "meta": m}


def write_one(job: dict) -> list[dict]:
    """1 元タスク → n ファイル。"""
    out = Path(job["out"])
    d = np.load(job["file"], allow_pickle=True)
    m = job["meta"]
    rows = []
    for src_idx, k, text in job["pairs"]:
        e = dict(m["episodes"][src_idx])
        task_id = f"lp_{job['stem']}_lang_{k}"
        fn = out / f"{job['stem'][:100]}_lp_lang_{k}.npz"
        if fn.exists():
            rows.append({"task_id": task_id, "file": fn.name, "suite": job["suite"], "n_ep": 1,
                         "instruction": text, "skipped": True})
            continue
        ep = {"ep": 0, "seed": int(e["seed"]), "success": bool(e["success"]),
              "collided": bool(e["collided"]), "steps": int(e["steps"]),
              "lerobot_episode_index": int(e.get("lerobot_episode_index", e["seed"])),
              "length": int(e.get("length", e["steps"])), "src_ep_idx": int(src_idx)}
        meta = {k2: v for k2, v in m.items() if k2 != "episodes"}
        meta.update({"task_id": task_id, "category": CATEGORY, "instruction": text,
                     "src_instruction": m["instruction"], "src_clean_file": Path(job["file"]).name,
                     "lang_bddl": f"{job['suite']}/{job['stem']}_language_{k}.bddl",
                     "harvest": "make_lang_pool_v1", "episodes": [ep]})
        payload = {f"{key}_0": d[f"{key}_{src_idx}"] for key in ("front", "wrist", "state", "action")}
        tmp = fn.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, meta=json.dumps(meta), **payload)
        os.replace(tmp, fn)
        rows.append({"task_id": task_id, "file": fn.name, "suite": job["suite"], "n_ep": 1,
                     "instruction": text, "skipped": False})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(R / "work/pool_lp"))
    ap.add_argument("--out", default=str(R / "work/pool_lp_lang"))
    ap.add_argument("--labels", default=str(R / "work/lp_lang_labels.csv"))
    ap.add_argument("--per-task", type=int, default=40)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry", action="store_true", help="計画と例だけ出す。書かない")
    a = ap.parse_args()

    if not BDDL.is_dir():
        print(f"★ LIBERO-plus の bddl が無い: {BDDL}（PARC_LIBERO_PLUS で指定）", file=sys.stderr)
        return 1
    cleans = sorted(Path(a.src).glob("*_lp_clean.npz"))
    if not cleans:
        print(f"★ clean が無い: {a.src}", file=sys.stderr)
        return 1
    plans = [plan_one(f, a.per_task) for f in cleans]
    total = sum(p["n"] for p in plans)
    n_para_all = sum(p["n_para"] for p in plans)
    n_uniq_used = len({t.lower() for p in plans for _, _, t in p["pairs"]})
    print(f"元タスク {len(plans)} / clean {sum(p['n_clean'] for p in plans)} 本 / "
          f"言い換え候補 {n_para_all} 種（元文と同一・重複を除く） / 複製予定 {total} 本"
          f"（使う言い換え {n_uniq_used} 種、1 本 1 種）", flush=True)
    for p in plans:
        flag = "" if p["n"] == a.per_task else "  ← 上限未達"
        print(f"  {p['suite']:<14} clean {p['n_clean']:>2} para {p['n_para']:>2} → {p['n']:>2}  {p['stem'][:70]}{flag}")
    print("\n例:")
    for p in plans[:3]:
        print(f"  [{p['instruction']}]")
        for _, k, t in p["pairs"][:3]:
            print(f"     language_{k}: {t}")
    if a.dry:
        return 0

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [{**p, "out": str(out)} for p in plans]
    t0 = time.time(); rows = []
    with Pool(a.workers) as pool:
        for rs in pool.imap_unordered(write_one, jobs):
            rows += rs
            print(f"  [{len(rows)}/{total}] {rs[0]['task_id'][:70]} … {time.time()-t0:.0f}s", flush=True)
    with open(a.labels, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["task_id", "file", "suite", "category", "category_official",
                                "difficulty_level", "n_ep", "n_success", "instruction"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["file"]):
            w.writerow({"task_id": r["task_id"], "file": r["file"], "suite": r["suite"],
                        "category": CATEGORY, "category_official": CATEGORY, "difficulty_level": "3",
                        "n_ep": 1, "n_success": 1, "instruction": r["instruction"]})
    size = sum(f.stat().st_size for f in out.glob("*.npz")) / 2**30
    print(f"完了 {len(rows)} 本（新規 {sum(not r['skipped'] for r in rows)}） → {out} "
          f"{size:.2f}GB / ラベル {a.labels}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
