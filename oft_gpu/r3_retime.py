#!/usr/bin/env python3
"""★ 10/31 深夜 長い手本の時間を縮める(暗記の π は手本 200 step 以上の課題で時間切れ、r3t1m 48k で成功 69%・150 未満は 98%)。
記録 records/2026-10-30/r3x.md。
r3_select_demos.py と同じ条件・同じ優先で選ぶ手本のうち --min-len 以上のものについて、行動列の時間を区間ごとに縮める:
  移動(手本の手先の速さ ≥ FAST)は ×r_move・ゆっくりは ×r_slow・掴み/離しの前後(グリッパ指令が変わる ±gw step)はそのまま。
  新しい 1 step の行動 = 元の行動(腕 6 次元)の積分を縮めた区間で取った差(= 進む量は同じ・速さが r 倍)。グリッパはその区間の終わりの指令。
  飽和の手前(腕の各次元 |a| ≤ amax)で r を自動で下げ、r は移動平均で均して急に変えない。終わりに止まる行動を足す(done までの余裕。再生は done で切る)。
同じ課題で再生して確かめる(collect_dpo の PARC_REPLAY = 成否・衝突・300 step・画像の撮り直しは普段どおり)。ここでは再生の元と一覧だけ作る。
  usage: r3_retime.py $P <tc.json> --cats "<カテゴリ,…>" --name rtA [--prefer tplcan_i0] [--min-len 200] [--r-move 1.3] [--r-slow 1.15] [--per-base N]
  出力: $P/r3gen/_smooth_src/<名前>/*.npz・$P/<名前>.json・.txt → r3_transplant.sh <名前> <並列数>
"""
import argparse, collections, hashlib, json, sys
from pathlib import Path
import numpy as np

sys.path[:0] = ["/work/kit/work/teacher", "/work/kit", "/work/kit/work"]
from tv1_common import base_of_name  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("P"); ap.add_argument("tc")
ap.add_argument("--cats", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--prefer", default="")
ap.add_argument("--skip", default="_smooth_src,evr1gv_i0,evr1gv2_i0")
ap.add_argument("--min-len", type=int, default=200)
ap.add_argument("--r-move", type=float, default=1.3); ap.add_argument("--r-slow", type=float, default=1.15)
ap.add_argument("--gw", type=int, default=8); ap.add_argument("--fast", type=float, default=0.006)
ap.add_argument("--amax", type=float, default=0.95); ap.add_argument("--hold", type=int, default=20)
ap.add_argument("--per-base", type=int, default=0, help="試しに基タスクごとに N 課題だけ")
ap.add_argument("--tasks-file", default="", help="この課題だけ")
ap.add_argument("--src-json", default="", help="選ばずにこの一覧({課題: [元の npz, 0]}、典型の移植の一覧など)の元を縮める")
a = ap.parse_args()
P = Path(a.P); G = P / "r3gen"
cat = {r["name"]: r["category"] for rows in json.load(open(a.tc)).values() for r in rows}
cats = set(c.strip() for c in a.cats.split(","))
skip = set(a.skip.split(","))
prefer = [x for x in a.prefer.split(",") if x]
only = set(l.strip() for l in open(a.tasks_file) if l.strip()) if a.tasks_file else None
best = {}
for d in ([] if a.src_json else sorted(x for x in G.iterdir() if x.is_dir())):
    if d.name in skip or "90" in d.name or d.name.endswith("sel") or d.name.startswith("rt") or d.name.startswith("dgte_t1m"):
        continue
    for f in d.glob("*.npz"):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        t = m["task_id"]
        if cat.get(t) not in cats or (only is not None and t not in only):
            continue
        if int(m.get("init_off") or 0) != 0 or int(m.get("seed0", 42)) != 42 or int(e.get("seed", 42)) != 42:
            continue
        if not e.get("success") or e.get("collided"):
            continue
        st = np.asarray(z["state_0"], np.float64)
        if len(st) >= 300 or len(st) < 4:
            continue
        ej = float(np.linalg.norm(np.diff(st[:, :3], 3, axis=0) / 0.05 ** 3, axis=1).mean())
        key = (prefer.index(d.name) if d.name in prefer else len(prefer) if d.name.startswith("ppds") else len(prefer) + 1, ej)
        if t not in best or key < best[t][0]:
            best[t] = (key, f, len(st))
todo = sorted(t for t, v in best.items() if v[2] >= a.min_len)
if a.src_json:
    best = {}
    for t, (f, _i) in json.load(open(a.src_json)).items():
        n = len(np.load(f, allow_pickle=True)["state_0"])
        best[t] = ((0, 0.0), Path(f), n)
    todo = sorted(t for t, v in best.items() if v[2] >= a.min_len and (only is None or t in only))
if a.per_base:
    nb = collections.Counter(); keep = []
    for t in sorted(todo, key=lambda t: hashlib.sha1(t.encode()).hexdigest()):
        if nb[base_of_name(t)] < a.per_base:
            keep.append(t); nb[base_of_name(t)] += 1
    todo = sorted(keep)


def retime(act, st):
    T = len(act)
    g = np.sign(act[:, 6]); sw = np.where(np.diff(g) != 0)[0] + 1
    sp = np.r_[np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1), 0.0]
    f = np.where(sp >= a.fast, a.r_move, a.r_slow)
    m = np.abs(act[:, :6]).max(1)
    f = np.minimum(f, np.maximum(1.0, a.amax / np.maximum(m, 1e-6)))
    k = np.ones(7) / 7
    f = np.convolve(np.pad(f, 3, mode="edge"), k, mode="valid")
    for s in sw:
        f[max(0, s - a.gw):s + a.gw] = 1.0
    cum = np.vstack([np.zeros(6), np.cumsum(act[:, :6].astype(np.float64), 0)])

    def A(x):
        i = int(np.floor(x)); fr = x - i
        return cum[T] if i >= T else cum[i] + fr * act[i, :6]
    tau = [0.0]
    while tau[-1] < T - 1e-9:
        tau.append(min(float(T), tau[-1] + float(f[min(int(tau[-1]), T - 1)])))
    out = []
    for i in range(len(tau) - 1):
        d = A(tau[i + 1]) - A(tau[i])
        gi = min(int(np.floor(tau[i + 1] - 1e-9)), T - 1)
        out.append(np.r_[np.clip(d, -1.0, 1.0), act[gi, 6]])
    hold = np.zeros((a.hold, 7)); hold[:, 6] = act[-1, 6]
    return np.vstack([np.asarray(out), hold]).astype(np.float32)


def ajerk(a6):
    return float(np.sqrt((np.diff(a6, n=3, axis=0) ** 2).mean()) / 0.05 ** 3) if len(a6) >= 4 else float("nan")


out = G / "_smooth_src" / a.name; out.mkdir(parents=True, exist_ok=True)
rep = {}; rows = []
for t in todo:
    _, f, n = best[t]
    z = np.load(f, allow_pickle=True)
    act = np.asarray(z["action_0"], np.float64); st = np.asarray(z["state_0"], np.float64)
    act = act[:len(st)]
    na = retime(act, st)
    dst = out / f.name
    np.savez_compressed(dst, meta=json.dumps({"task_id": t, "retime_of": f"{f.parent.name}/{f.name}", "r_move": a.r_move, "r_slow": a.r_slow}),
                        action_0=na)
    rep[t] = [str(dst), 0]
    rows.append((n, len(na) - a.hold, ajerk(act[:, :6]), ajerk(na[:len(na) - a.hold, :6]), float((np.abs(na[:, :6]) >= 0.999).any(1).mean())))
(P / f"{a.name}.json").write_text(json.dumps(rep)); (P / f"{a.name}.txt").write_text("\n".join(rep) + "\n")
R = np.array(rows) if rows else np.zeros((1, 5))
print(f"{len(rep)} 課題 → {P / a.name}.json(r_move {a.r_move}・r_slow {a.r_slow})")
print(f"  長さ 中央 {np.median(R[:, 0]):.0f} → {np.median(R[:, 1]):.0f}(行動列、done まではこれより短いことがある)・"
      f"行動の jerk 中央 {np.median(R[:, 2]):.0f} → {np.median(R[:, 3]):.0f}・飽和した step の割合 中央 {np.median(R[:, 4]):.3f}")
print(f"  基タスク: {dict(collections.Counter(base_of_name(t)[:40] for t in rep))}")
