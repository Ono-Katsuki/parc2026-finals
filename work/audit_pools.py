#!/usr/bin/env python3
"""学習プールの監査(2026-09-29、ユーザーの指示)。

R2 の配合に入るプールを全部、同じ物差しで調べる。HF 上のものは HfFileSystem の範囲読みで meta と行動列だけ読み、画像は落とさない。
採用 = success ∧ ¬collided(make_mix と同じ)。採用エピソードについて:
  衝突の記録   : max_disp が無い / 1mm 超なのに collided=False
  時間         : steps > 300(本選の上限)/ meta の max_steps が 300 以外
  速さの加工   : speed ≠ 1 / servo(bang-bang で 09/24 に学習から外した型)
  行動         : グリッパが ±1 以外 / 並進の飽和率 / |a| の最大 / jerk
  配線         : meta の wiring
  漏れ         : 物差し(t2/t1_ruler/t2b/t1b/eval7/l90r)の task_id
  解けない基タスク、Objects Layout の移動型(9/1 の register 修正より前は元の init のまま収集された)
各プールの採用エピソード 1 本の先頭フレーム(正面・手首)を /tmp/audit_imgs に保存して向きと配線を目で見る。
"""
import collections
import csv
import io
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "oft_gpu"))
from rp_pick_tasks import base_of  # noqa: E402

TOK = {"HF_DATA_USER": Path.home() / ".hf_token_data", "HF_DATA2_USER": Path.home() / ".hf_token_data2"}
POOLS = [  # (名前, 場所)。場所は "local:<dir>" か "hf:<repo>:<path>"
    ("dpo_data", "hf:HF_DATA2_USER/parc2026-data2:dpo_data"),
    ("pool_pi05", "hf:HF_DATA_USER/parc2026-data:pool_pi05"),
    ("pool_oft", "hf:HF_DATA_USER/parc2026-data:pool_oft"),
    ("pool_t2boost", "hf:HF_DATA_USER/parc2026-data:pool_t2boost"),
    ("pool_fast_t12", "hf:HF_DATA_USER/parc2026-data:pool_fast_t12"),
    ("pool_fast_struct", "hf:HF_DATA_USER/parc2026-data:pool_fast_struct"),
    ("pool_self_oft", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_self_oft"),
    ("pool_kick_camera", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_kick_camera"),
    ("pool_kick_noise", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_kick_noise"),
    ("pool_kick_objects", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_kick_objects"),
    ("pool_kick_ris", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_kick_ris"),
    ("pool_kick_background", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_kick_background"),
    ("pool_rp_oft_objects", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_rp_oft_objects"),
    ("pool_rp_pi_objects", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_rp_pi_objects"),
    ("pool_rp_oft_camera", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_rp_oft_camera"),
    ("pool_rp_oft_noise", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_rp_oft_noise"),
    ("pool_rp_pi_noise", "hf:HF_DATA_USER/parc2026-data:pool_rp/pool_rp_pi_noise"),
    ("pool_mac_t12", "local:work/pool_mac_t12"),
    ("pool_mac_t12_pi", "local:work/pool_mac_t12_pi"),
    ("pool_mac_t12_rb", "local:work/pool_mac_t12_rb"),
    ("pool_mac_t12_pi_rb", "local:work/pool_mac_t12_pi_rb"),
    ("pool_l90_replay", "local:work/pool_l90_replay"),
    ("pool_l90_replay_ol", "local:work/pool_l90_replay_ol"),
]


def ruler_ids() -> set:
    ids = set()
    ev = R / "work/evalcfg"
    for f in ("t2_tasks.txt", "t1_ruler_tasks.txt", "t2b_tasks.txt", "t1b_tasks.txt", "l90r_cand.txt", "l90r_ol_tasks.txt", "l90b_tasks.txt"):
        if (ev / f).exists():
            ids |= {l.strip() for l in open(ev / f) if l.strip()}
    for f in ("eval_set_7cat.csv", "eval_set_7cat_confirm.csv", "eval_set_noise_strat.csv"):
        p = R / "work/eval7" / f
        if p.exists():
            ids |= {r["task_id"] for r in csv.DictReader(open(p))}
    return ids


RULER = ruler_ids()
UNSOLV = set()
for f in ("unsolvable_base.txt", "l90_unsolvable_base.txt"):
    p = R / "work/evalcfg" / f
    if p.exists():
        UNSOLV |= {l.strip() for l in open(p) if l.strip()}
DT = 0.05
_fs = {}
_lock = threading.Lock()


def hfs(owner):
    with _lock:
        if owner not in _fs:
            from huggingface_hub import HfFileSystem
            _fs[owner] = HfFileSystem(token=TOK[owner].read_text().strip())
        return _fs[owner]


def list_files(loc):
    if loc.startswith("local:"):
        return sorted(str(p) for p in (R / loc[6:]).glob("*.npz"))
    _, repo, path = loc.split(":", 2)
    fs = hfs(repo.split("/")[0])
    return sorted(f for f in fs.ls(f"datasets/{repo}/{path}", detail=False) if f.endswith(".npz"))


def open_npz(loc, f):
    if loc.startswith("local:"):
        return np.load(f, allow_pickle=True)
    repo = loc.split(":", 2)[1]
    fh = hfs(repo.split("/")[0]).open(f, "rb", block_size=256 * 1024)
    return np.load(fh, allow_pickle=True)


def audit_file(loc, f, want_img):
    out = {"eps": 0, "acc": 0, "rows": [], "img": None, "err": None, "meta_keys": [], "ep_keys": []}
    try:
        z = open_npz(loc, f)
        m = json.loads(str(z["meta"]))
        out["meta_keys"] = sorted(m.keys())
        tid = m.get("task_id", "?"); cat = m.get("category", "?")
        for i, e in enumerate(m.get("episodes", [])):
            out["eps"] += 1
            out["ep_keys"] = sorted(e.keys())
            if not e.get("success") or e.get("collided"):
                continue
            out["acc"] += 1
            k = f"action_{i}" if f"action_{i}" in z.files else None
            a = np.asarray(z[k], np.float64) if k else None
            r = {"tid": tid, "cat": cat, "steps": e.get("steps"), "max_disp": e.get("max_disp"),
                 "speed": e.get("speed", m.get("speed")), "mode": e.get("mode", m.get("mode")),
                 "max_steps": m.get("max_steps"), "wiring": m.get("wiring"), "kick": bool(e.get("kick_steps")),
                 "suite": m.get("suite")}
            if a is not None and len(a):
                g = np.unique(np.round(a[:, 6], 3))
                # ±1 から少しずれる(π は -1.008 など)のは可。0/1 表現や中間値(|g| が 1 から 0.1 以上離れる)を異常とする
                r.update(T=len(a), grip_ok=bool(np.all(np.abs(np.abs(g) - 1.0) < 0.1)), grip_vals=g[:4].tolist(),
                         sat=float(np.mean(np.abs(a[:, :3]) >= 0.999)), amax=float(np.max(np.abs(a[:, :6]))),
                         jerk=float(np.sqrt((np.diff(a[:, :6], n=3, axis=0) ** 2).mean()) / DT ** 3) if len(a) >= 4 else None)
            out["rows"].append(r)
            if want_img and out["img"] is None:
                try:
                    fr = z[f"front_{i}"]; wr = z[f"wrist_{i}"]
                    out["img"] = (bytes(fr[0]), bytes(wr[0]))
                except Exception as ex:
                    out["img"] = ("ERR", str(ex)[:60])
    except Exception as ex:
        out["err"] = f"{type(ex).__name__}: {str(ex)[:100]}"
    return out


def main():
    only = set(sys.argv[1:])
    os.makedirs("/tmp/audit_imgs", exist_ok=True)
    report = {}
    for name, loc in POOLS:
        if only and name not in only:
            continue
        try:
            files = list_files(loc)
        except Exception as ex:
            print(f"★ {name}: 一覧失敗 {ex}", flush=True); continue
        res = []
        with ThreadPoolExecutor(16) as ex:
            futs = [ex.submit(audit_file, loc, f, j == 0) for j, f in enumerate(files)]
            for fu in futs:
                res.append(fu.result())
        rows = [r for x in res for r in x["rows"]]
        errs = [x["err"] for x in res if x["err"]]
        img = next((x["img"] for x in res if x["img"]), None)
        if img and img[0] != "ERR":
            from PIL import Image
            for tag, b in zip(("front", "wrist"), img):
                try:
                    Image.open(io.BytesIO(b)).convert("RGB").resize((128, 128)).save(f"/tmp/audit_imgs/{name}__{tag}.png")
                except Exception:
                    pass
        c = collections.Counter
        s = {
            "files": len(files), "eps": sum(x["eps"] for x in res), "acc": len(rows), "read_err": len(errs),
            "err_example": errs[:1],
            "meta_keys": sorted({k for x in res for k in x["meta_keys"]}), "ep_keys": sorted({k for x in res for k in x["ep_keys"]}),
            "cats": dict(c(r["cat"] for r in rows)),
            "max_disp_missing": sum(r["max_disp"] is None for r in rows),
            "max_disp_gt1mm": sum(r["max_disp"] is not None and r["max_disp"] > 1e-3 for r in rows),
            "steps_gt300": sum((r["steps"] or 0) > 300 for r in rows),
            "max_steps_vals": dict(c(str(r["max_steps"]) for r in rows)),
            "speed_ne1": sum(r["speed"] not in (None, 1, 1.0) for r in rows),
            "servo": sum(r["mode"] == "servo" for r in rows),
            "grip_bad": sum(r.get("grip_ok") is False for r in rows),
            "grip_bad_example": next((r.get("grip_vals") for r in rows if r.get("grip_ok") is False), None),
            "no_action": sum("T" not in r for r in rows),
            "sat_mean": float(np.mean([r["sat"] for r in rows if "sat" in r])) if rows else None,
            "amax_gt1": sum((r.get("amax") or 0) > 1.0 + 1e-6 for r in rows),
            "jerk_med": float(np.median([r["jerk"] for r in rows if r.get("jerk") is not None])) if rows else None,
            "wiring": dict(c(str(r["wiring"]) for r in rows)),
            "leak": sum(r["tid"] in RULER for r in rows),
            "unsolvable": sum(base_of(r["tid"]) in UNSOLV for r in rows),
            "ol_level_moved": sum(r["cat"] == "Objects Layout" and bool(re.search(r"_level\d|_moved_", r["tid"])) for r in rows),
            "kick_eps": sum(r["kick"] for r in rows),
        }
        report[name] = s
        print(f"== {name}: files {s['files']} eps {s['eps']} 採用 {s['acc']} 読めない {s['read_err']} | "
              f"max_disp 無 {s['max_disp_missing']} >1mm {s['max_disp_gt1mm']} | >300step {s['steps_gt300']} {s['max_steps_vals']} | "
              f"速さ≠1 {s['speed_ne1']} servo {s['servo']} | グリッパ異常 {s['grip_bad']} {s['grip_bad_example'] or ''} | "
              f"飽和 {s['sat_mean'] if s['sat_mean'] is None else round(s['sat_mean'], 3)} |a|>1 {s['amax_gt1']} jerk {s['jerk_med'] if s['jerk_med'] is None else round(s['jerk_med'])} | "
              f"配線 {s['wiring']} | 漏れ {s['leak']} 解けない {s['unsolvable']} OL移動型 {s['ol_level_moved']} kick {s['kick_eps']}", flush=True)
        json.dump(report, open(R / "work/evalcfg/pool_audit_2026-09-29.json", "w"), indent=1)
    print("AUDIT_DONE")


if __name__ == "__main__":
    main()
