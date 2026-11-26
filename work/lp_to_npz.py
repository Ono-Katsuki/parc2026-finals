#!/usr/bin/env python3
"""Sylvest/libero_plus_lerobot(LeRobot v2.1) → 我々の npz プール(v15 スキーマ, flat JPEG)。

    ./venv/bin/python work/lp_to_npz.py --limit 20 --workers 2 --out work/pool_lp --labels work/lp_labels.csv
    nohup ./venv/bin/python work/lp_to_npz.py --workers 2 > work/lp_to_npz.log 2>&1 &

## スキーマ対応(実データで確認した事実。推測は ★ で明示)
- 画像: lerobot は 256x256 **正立**(ロボットが上)。我々のプールは sim の生出力(上下左右反転前、
  128x128)を保存し、学習器/policy_server が `[::-1, ::-1]` を掛ける約束。
  → lerobot フレームに `[::-1, ::-1]` を掛けて生の向きに戻し、128x128(LANCZOS)に縮めて JPEG q85。
  手首も同じ(work/pool_lp_orientation_check.png で目視確認済み)。
  ★ 縮小フィルタは推測(sim の 128 直描画と完全一致はしない)。
- state: lerobot 8 = eef_pos(3) + axisangle(3) + gripper_qpos(2)。
  我々 9 = eef_pos(3) + eef_quat xyzw(4) + gripper_qpos(2)。
  軸角→四元数は train_sft_pi05*._quat2axisangle(xyzw, w=q[3]) の逆写像。座標系は同じ world frame
  (同一タスクの初期 EE 位置が 1〜2cm 以内で一致、z: kitchen 1.17 / object 0.26 / living 0.68)。
- action: 両者とも LIBERO の [-1,1] 規約 7 次元、グリッパ -1=開/+1=閉。無変換。
- JPEG 列: collect_dpo.py と同じ「4 byte LE 長さ + JPEG bytes」連結の uint8 配列。
- meta.episodes[]: dpo_data_loader.Episode が要求する seed/success/collided/steps を持たせる。
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
ROOT = R / "work/libero_plus_lerobot"
CAT_KEY = {"Camera Viewpoints": "camera", "Light Conditions": "light",
           "Background Textures": "background", "Sensor Noise": "noise",
           "Objects Layout": "layout", "Robot Initial States": "ris",
           "Language Instructions": "lang", "clean": "clean"}
IMG = 128
JPEG_Q = 85


def aa2quat(aa: np.ndarray) -> np.ndarray:
    """軸角(3) → 四元数 xyzw。_quat2axisangle の逆写像(角度が π を超えれば w<0 を再現)。"""
    ang = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = np.where(ang > 1e-9, aa / np.maximum(ang, 1e-9), 0.0)
    return np.concatenate([axis * np.sin(ang / 2), np.cos(ang / 2)], axis=-1).astype(np.float32)


def quat2aa(q: np.ndarray) -> np.ndarray:
    """検証用: train_sft_pi05_fast._quat2axisangle と同じ式(ベクトル版)。"""
    w = np.clip(q[..., 3:4], -1, 1)
    den = np.sqrt(1 - w * w)
    return np.where(den > 1e-9, q[..., :3] * 2 * np.arccos(w) / np.maximum(den, 1e-9), 0.0)


def jpg(img: np.ndarray) -> bytes:
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(img[::-1, ::-1]))  # 正立 → sim 生の向き
    if im.size != (IMG, IMG):
        im = im.resize((IMG, IMG), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=JPEG_Q)
    return b.getvalue()


def flat(frames: list[bytes]) -> np.ndarray:
    return np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in frames), np.uint8)


def decode_video(ep: int, cam: str) -> list[bytes]:
    import av
    p = ROOT / f"videos/chunk-{ep // 1000:03d}/observation.images.{cam}/episode_{ep:06d}.mp4"
    out = []
    with av.open(str(p)) as c:
        for f in c.decode(c.streams.video[0]):
            out.append(jpg(f.to_ndarray(format="rgb24")))
    return out


def load_ep(ep: int):
    import pyarrow.parquet as pq
    tb = pq.read_table(str(ROOT / f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet"),
                       columns=["observation.state", "action"])
    st = np.stack(tb.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32)
    ac = np.stack(tb.column("action").to_numpy(zero_copy_only=False)).astype(np.float32)
    st9 = np.concatenate([st[:, :3], aa2quat(st[:, 3:6]), st[:, 6:8]], axis=1).astype(np.float32)
    return st9, ac


def convert_group(job: dict) -> dict:
    """1 グループ(元タスク × カテゴリ) → 1 npz。"""
    out = Path(job["out"]); fn = out / job["file"]
    t0 = time.time()
    payload, episodes = {}, []
    for k, ep in enumerate(job["eps"]):
        st, ac = load_ep(ep)
        fr, wr = decode_video(ep, "front"), decode_video(ep, "wrist")
        n = min(len(st), len(fr), len(wr))
        if not (len(st) == len(fr) == len(wr)):
            print(f"  ★ 長さ不一致 ep{ep}: state {len(st)} front {len(fr)} wrist {len(wr)} → {n} に切詰", flush=True)
        payload[f"front_{k}"] = flat(fr[:n]); payload[f"wrist_{k}"] = flat(wr[:n])
        payload[f"state_{k}"] = st[:n]; payload[f"action_{k}"] = ac[:n]
        episodes.append({"ep": k, "seed": int(ep), "success": True, "collided": False,
                         "steps": int(n), "lerobot_episode_index": int(ep), "length": int(n)})
    meta = {"task_id": job["task_id"], "category": job["category"], "instruction": job["instruction"],
            "suite": job["suite"], "src_task": job["stem"], "src_pool": "Sylvest/libero_plus_lerobot",
            "harvest": "lp_to_npz_v1", "img": IMG, "jpeg_q": JPEG_Q, "orientation": "sim_raw",
            "state_layout": "eef_pos3+eef_quat_xyzw4+gripper_qpos2", "round": 0, "seed0": 0,
            "episodes": episodes}
    tmp = fn.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **payload)
    os.replace(tmp, fn)
    return {"file": job["file"], "task_id": job["task_id"], "suite": job["suite"],
            "category": job["category"], "n_ep": len(episodes),
            "mb": fn.stat().st_size / 1e6, "sec": time.time() - t0,
            "frames": int(sum(e["steps"] for e in episodes))}


def write_labels(rows: list[dict], path: Path):
    cols = ["task_id", "file", "suite", "category", "category_official", "difficulty_level", "n_ep", "n_success"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader()
        for r in sorted(rows, key=lambda r: r["file"]):
            w.writerow({"task_id": r["task_id"], "file": r["file"], "suite": r["suite"],
                        "category": r["category"], "category_official": r["category"],
                        "difficulty_level": "3", "n_ep": r["n_ep"], "n_success": r["n_ep"]})


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R / "work/pool_lp"))
    ap.add_argument("--labels", default=str(R / "work/lp_labels.csv"))
    ap.add_argument("--ep-labels", default=str(R / "work/lp_episode_labels.csv"),
                    help="classify_lp3.py の出力(episode_index, category, stem, suite, task)")
    ap.add_argument("--limit", type=int, default=0, help="先頭 N エピソードだけ(動作確認)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=25.0)
    ap.add_argument("--max-out-gb", type=float, default=15.0)
    ap.add_argument("--category", default="", help="このカテゴリだけ(例 'Camera Viewpoints')")
    ap.add_argument("--max-per-group", type=int, default=0,
                    help="元タスク×カテゴリごとの上限本数(episode_index 昇順で先頭 N)。全量 14.4GB は空きに入らないので均等に間引く")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(a.ep_labels)))
    if a.limit:
        rows = rows[:a.limit]
    groups: dict[tuple, list] = defaultdict(list)
    info = {}
    for r in rows:
        if a.category and r["category"] != a.category:
            continue
        key = (r["stem"], r["category"])
        groups[key].append(int(r["episode_index"]))
        info[key] = r
    jobs = []
    for (stem, cat), eps in sorted(groups.items()):
        ck = CAT_KEY.get(cat, cat.lower().replace(" ", "_"))
        fn = f"{stem[:100]}_lp_{ck}.npz"
        if (out / fn).exists():
            continue
        eps = sorted(eps)
        if a.max_per_group:
            eps = eps[:a.max_per_group]
        jobs.append({"out": str(out), "file": fn, "eps": eps, "stem": stem,
                     "task_id": f"lp_{stem}_{ck}", "category": cat,
                     "instruction": info[(stem, cat)]["task"], "suite": info[(stem, cat)]["suite"]})
    n_eps = sum(len(j["eps"]) for j in jobs)
    print(f"グループ {len(groups)} / 未変換 {len(jobs)} / エピソード {n_eps} / workers {a.workers} "
          f"/ 空き {free_gb(out):.1f}GB", flush=True)

    done_rows = []
    # 既存(再開)ぶんをラベルに含める
    for f in sorted(out.glob("*.npz")):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        done_rows.append({"file": f.name, "task_id": m["task_id"], "suite": m["suite"],
                          "category": m["category"], "n_ep": len(m["episodes"])})
    t0 = time.time(); n_done = 0; fr_done = 0
    # 大きいグループ(=処理が長い)を先に回して末尾の片肺を減らす
    jobs.sort(key=lambda j: -len(j["eps"]))
    with Pool(a.workers) as p:
        for res in p.imap_unordered(convert_group, jobs):
            done_rows.append(res); n_done += len([j for j in jobs if j["file"] == res["file"]][0]["eps"])
            fr_done += res["frames"]
            write_labels(done_rows, Path(a.labels))
            used = sum(f.stat().st_size for f in out.glob("*.npz")) / 2**30
            el = time.time() - t0
            eta = el / max(n_done, 1) * (n_eps - n_done)
            print(f"[{n_done}/{n_eps}] {res['file'][:70]} n={res['n_ep']} {res['mb']:.0f}MB "
                  f"{res['sec']:.0f}s | 出力 {used:.2f}GB 空き {free_gb(out):.1f}GB "
                  f"経過 {el/60:.0f}分 残り {eta/60:.0f}分", flush=True)
            if free_gb(out) < a.min_free_gb or used > a.max_out_gb:
                print(f"★ 停止: 空き {free_gb(out):.1f}GB / 出力 {used:.2f}GB", flush=True)
                p.terminate(); break
    write_labels(done_rows, Path(a.labels))
    print(f"完了 {n_done}/{n_eps} エピソード → {a.labels} ({len(done_rows)} 行)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
