#!/bin/bash
# ★ 11/01 DAgger の先生の段(records/2026-10-30/r3x.md「詰めの DAgger」): 評価の記録(collect_dpo の形、init 0・seed 42)の失敗から、
#   先生 v1 に続きを動かさせる。不可能族(work/evalcfg/unsolvable_base.txt)と手本 0 本の穴(r3holes_T1/T2.txt)の課題は除く。
#   <記録 dir> に DONE が出来るまで待つ(評価レーンが results/ へ写し終えた印)。出力 r3gen/<出力名>、ログ r3tchr_<出力名>_<i>.log。
#   後で oft_gpu/r3_build_fill.py <出力> <記録 dir> <通しの手本 dir>(back が最小の成功 1 本)→ r3_smooth_sel.sh で平滑化。
#   usage: setsid nohup bash ~/r3x/dag_tchr.sh <記録 dir> <出力名> [並列 3] >> ~/data/parc/dag_tchr_<出力名>.log 2>&1 < /dev/null &
#   例: dag_tchr.sh ~/data/parc/results/r3_r3t2mc200000_memE dagt2_tchr_memE
set -uo pipefail
P=$HOME/data/parc; R=${1:?記録 dir}; ON=${2:?出力名}; N=${3:-3}; OUT=$P/r3gen/$ON; W=/work/dag_$ON; PY=$HOME/venv_parc/bin/python
mkdir -p "$OUT" "$W"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:/work/kit PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg PYTHONUNBUFFERED=1
say() { echo "$(date '+%m/%d %H:%M') dag_tchr[$ON]: $*"; }
say "待機: $R/DONE"
until [ -f "$R/DONE" ]; do sleep 60; done
"$PY" - "$R" "$P" > "$W/fix.txt" <<'PY'
import glob, json, os, sys
import numpy as np
R, P = sys.argv[1:3]
uns = [l.strip() for l in open("/work/kit/work/evalcfg/unsolvable_base.txt") if l.strip()]
holes = set()
for h in ("r3holes_T1.txt", "r3holes_T2.txt"):
    if os.path.exists(os.path.join(P, h)):
        holes |= {l.strip() for l in open(os.path.join(P, h)) if l.strip()}
fx = set(); s = n = imp = hole = 0
for f in glob.glob(R + "/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    for e in m.get("episodes", []):
        n += 1; s += bool(e.get("success"))
        if e.get("success"):
            continue
        t = m["task_id"]
        if any(t.startswith(u) for u in uns):
            imp += 1
        elif t in holes:
            hole += 1
        else:
            fx.add(t)
print("\n".join(sorted(fx)))
print(f"成功 {s}/{n}・失敗のうち不可能族 {imp}・手本なし {hole}・直す候補 {len(fx)} 課題", file=sys.stderr)
PY
nf=$(grep -c . "$W/fix.txt"); say "直す候補 $nf 課題"
[ "$nf" -gt 0 ] || { say "DAG_TCHR_DONE(候補なし)"; exit 0; }
for i in $(seq 0 $((N - 1))); do
  ( cd /work/kit && env PARC_FIN=/nonexistent_fin setsid nohup nice -n 10 "$PY" work/teacher/teacher_v1.py --pool-dirs "$R" --tasks-file "$W/fix.txt" \
      --no-ruler-skip --prefix-img --allow-replay-mismatch --replay-tol 0.02 --per-base 1000 --min-bright 0 --backs 15,35,70 --out "$OUT" \
      --workdir "/work/tv1_wd_${ON}_$i" --shard "$i/$N" > "$P/r3tchr_${ON}_$i.log" 2>&1 < /dev/null & ) > /dev/null 2>&1
done
say "DAG_TCHR_LAUNCHED($N 本)"
