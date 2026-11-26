#!/bin/bash
# ★ 11/01 r3t3m(T3 の手本を全部 π に覚えさせる、T1 の r3t1m・T2 の r3t2m の T3 版)の配合 /work/mix_r3_r3t3m を作る。記録 records/2026-10-30/r3x.md。
#   ユーザーの指示→ 網羅した格子のマスを覚えさせる。π は T1 で 1 課題 約 430 点で手本ありの 96% を覚えた。
#   make_mix・r3_select_demos は T3 を全部捨てる(tc.json に無い・カテゴリ外・LIBERO-90 扱い)→ 群のフォルダへ直接 symlink し GROUPS.json を置く
#   (r3_pi.sh の学習レーンは GROUPS.json があれば make_mix を飛ばす。学習器 train_sft_pi05_fast.py は teacher_x の npz をそのまま読める)。
#   群(stride):
#     t3grid 1  = 格子の手本(10/28〜11/01 の全周: HF_DATA2_USER の pool_t3g1028_*・pool_t3art1028・pool_t3g1031_p4*・pool_t3g1101_d6m*、
#                 box の ~/data/parc/pool_t3g1101_*(p5・d6・直線の先生 dz*)、katsukiono の t3pools/(Mac の d7m 以降、HF_DATA2_USER は満杯))
#                 + R2 期の合成の組み合わせ・学習外 55 の手本(pool_t3c10*・pool_t3u10*)
#     t3r2   R3T3M_R2_STRIDE(既定 3)   = R2 の T3(pool_t3s/s2/s3/v/v2 = 公式例題の初期状態・見た目の変種、pool_t3x2/b/b2)。少ない課題に偏っているので間引く
#     t3lang R3T3M_LANG_STRIDE(既定 6) = 言い換えの写し(pool_t3lang)
#   除く: r2t3f_exclude.txt・*_black のプール・300 step 超・真っ黒な画像(box で作ったプールは未点検 → ここで 3 枚を見る)
#   usage: bash ~/r3x/r3t3m_data.sh >> ~/data/parc/r3t3m_data.log 2>&1   (学習の直前にもう一度。並びは名前順で毎回同じ)
set -uo pipefail
P=$HOME/data/parc; KIT=/work/kit; T3=/work/t3pools; MIX=${R3T3M_MIX:-/work/mix_r3_r3t3m}; PYB=$HOME/venv_parc/bin/python
say() { echo "$(date '+%m/%d %H:%M') r3t3m_data: $*"; }
mkdir -p "$T3"
# 1) HF_DATA2_USER(data2)と katsukiono(main)から、まだ box に無いプールを取る
ONSWO="pool_t3s pool_t3s2 pool_t3s3 pool_t3v pool_t3v2 pool_t3x2 pool_t3b pool_t3b2 pool_t3lang pool_t3c1019 pool_t3c1020 pool_t3u1019 pool_t3u1020 pool_t3u1020h pool_t3u1020i
       pool_t3g1028_p1a pool_t3g1028_p1b pool_t3g1028_p1d pool_t3g1028_p2a pool_t3g1028_p2b pool_t3g1028_p3a pool_t3g1028_p3b pool_t3art1028
       pool_t3g1031_p4a pool_t3g1031_p4b pool_t3g1101_d6ma pool_t3g1101_d6mb"
for spec in "HF_DATA2_USER/parc2026-data2:$P/.hf_token_data2:" "katsukiono/parc2026-box:$HOME/hf_token_main.txt:t3pools/"; do
  IFS=: read -r repo tokf pre <<< "$spec"
  [ -s "$tokf" ] || { say "★ $tokf が無い → $repo は飛ばす"; continue; }
  HF_TOKEN=$(cat "$tokf") "$PYB" - "$repo" "$T3" "$pre" $ONSWO <<'PY' || say "★ $repo の取得に失敗(続行)"
import os, sys, shutil
from huggingface_hub import HfApi, snapshot_download
repo, dst, pre = sys.argv[1:4]; want_on = sys.argv[4:]
api = HfApi(token=os.environ["HF_TOKEN"])
try:
    top = [f.path for f in api.list_repo_tree(repo, path_in_repo=pre.rstrip("/") or None, repo_type="dataset")]
except Exception as e:
    print("  一覧が取れない", repo, type(e).__name__); raise SystemExit(0)
names = {p[len(pre):] if pre else p for p in top}
want = sorted(n for n in names if n.startswith("pool_t3") and (n in want_on or pre) and not n.endswith("_black"))
for n in want:
    hf = sum(1 for f in api.list_repo_tree(repo, path_in_repo=pre + n, repo_type="dataset") if f.path.endswith(".npz"))
    loc = len([f for f in os.listdir(f"{dst}/{n}") if f.endswith(".npz")]) if os.path.isdir(f"{dst}/{n}") else 0
    if loc >= hf:
        print(f"  {n}: 手元 {loc} / HF {hf}(取得済み)"); continue
    tmp = f"{dst}/_dl"
    snapshot_download(repo, repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=[pre + n + "/*.npz"], local_dir=tmp, max_workers=16)
    os.makedirs(f"{dst}/{n}", exist_ok=True)
    for f in os.listdir(f"{tmp}/{pre}{n}"):
        shutil.move(f"{tmp}/{pre}{n}/{f}", f"{dst}/{n}/{f}")
    loc = len([f for f in os.listdir(f"{dst}/{n}") if f.endswith(".npz")])
    print(f"  {n}: 取得 {loc} / HF {hf} {'OK' if loc == hf else '★ 欠け'}")
PY
done
# 2) 群へ symlink(真っ黒・300 step 超・除外の一覧は外す)
rm -rf "$MIX"; mkdir -p "$MIX"/{t3grid,t3r2,t3lang}
"$PYB" - "$MIX" "$T3" "$P" "$KIT/work/evalcfg/r2t3f_exclude.txt" "${R3T3M_R2_STRIDE:-3}" "${R3T3M_LANG_STRIDE:-6}" <<'PY'
import glob, io, json, os, sys, zipfile
from collections import Counter
import numpy as np
from PIL import Image
mix, t3, P, exf, s_r2, s_lang = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
ex = {l.strip() for l in open(exf) if l.strip()} if os.path.exists(exf) else set()
R2 = {"pool_t3s", "pool_t3s2", "pool_t3s3", "pool_t3v", "pool_t3v2", "pool_t3x2", "pool_t3b", "pool_t3b2"}
pools = sorted({d for d in glob.glob(f"{t3}/pool_t3*") + glob.glob(f"{P}/pool_t3g1101_*") if os.path.isdir(d) and not d.endswith("_black")},
               key=lambda d: os.path.basename(d))
seen = set(); cnt = Counter(); steps = Counter(); drop = Counter(); cells = {}

def frames(z, k):
    b = z[k].tobytes(); out = []; i = 0
    while i + 4 <= len(b):
        n = int.from_bytes(b[i:i + 4], "little"); out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out

for d in pools:
    pn = os.path.basename(d)
    if pn in seen:
        continue
    seen.add(pn)
    g = "t3lang" if pn == "pool_t3lang" else ("t3r2" if pn in R2 else "t3grid")
    check = d.startswith(P)                     # box で作ったプールは未点検 → 真っ黒を見る
    for f in sorted(glob.glob(f"{d}/*.npz")):
        b = os.path.basename(f)
        if f"{pn}/{b}" in ex:
            drop["除外の一覧"] += 1; continue
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            drop["読めない"] += 1; continue
        T = int(e.get("steps") or len(z["action_0"]))
        if T > 300 or not e.get("success", True) or e.get("collided"):
            drop["300 超・失敗"] += 1; continue
        if check:
            try:
                fr, wr = frames(z, "front_0"), frames(z, "wrist_0"); idx = [0, len(fr) // 2, len(fr) - 1]
                if any(np.asarray(Image.open(io.BytesIO(x[i])).convert("RGB")).mean() < 3 for x in (fr, wr) for i in idx):
                    drop["真っ黒"] += 1; continue
            except Exception:
                drop["画像が読めない"] += 1; continue
        os.symlink(f, f"{mix}/{g}/{pn}__{b}")
        cnt[g] += 1; steps[g] += T
        if g == "t3grid":
            cells.setdefault(m["task_id"], 0); cells[m["task_id"]] += 1
st = {"t3grid": 1, "t3r2": s_r2, "t3lang": s_lang}
json.dump(st, open(f"{mix}/GROUPS.json", "w"))
tot = sum(steps[g] / st[g] for g in st)
for g in st:
    print(f"  {g:7s} {cnt[g]:5d} 本・step 計 {steps[g]:9,d} → stride {st[g]} ≈ {steps[g] / st[g] / 1000:6.1f}k 点({steps[g] / st[g] / max(tot, 1):.0%})")
print(f"  除いた {dict(drop)}")
v = sorted(cells.values())
print(f"  格子のマス {len(cells)}・1 マスの手本 中央 {v[len(v) // 2] if v else 0}・15 本以上 {sum(x >= 15 for x in v)}・1〜2 本 {sum(x <= 2 for x in v)}")
print(f"  1 周の点 {tot / 1000:.0f}k → batch 8 で {tot / 8 / 1000:.1f}k step")
json.dump({"cells": cells, "count": cnt, "steps": steps}, open(f"{mix}/R3T3M_MIX.json", "w"))
PY
say "R3T3M_DATA_DONE $MIX"
