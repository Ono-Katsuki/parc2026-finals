#!/bin/bash
# ★ 10/30 夜 手本の移植を回す(r3_transplant.py の一覧を collect_dpo の PARC_REPLAY で再生。GPU の推論なし・sim だけ)。記録 records/2026-10-30/r3x.md。
#   usage: r3_transplant.sh <名前> [並列数 4] [collect_dpo の場所]   入力 $P/<名前>.json・.txt → 出力 $P/r3gen/<名前>_i0(採点の条件 init 0・seed 42)
#   成否・衝突・300 step・保存は普段の収集と同じ(本当に成功したものだけが手本、画像は移植先の変種で撮り直し)
set -uo pipefail
NAME=$1; NP=${2:-4}; COL=${3:-/work/kit/work/collect_dpo_r.py}
ROOT=/work; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python
OUT=${TPL_OUT:-$P/r3gen/${NAME}_i0}; W=$ROOT/tpl_$NAME; mkdir -p "$OUT" "$W"   # ★ 10/31 TPL_OUT: 失敗も含む再生の出力を /work に置く(r3_smooth_sel.sh が成功だけを r3gen へ写す)
TCF=${PARC_TC_OVERRIDE:-$KIT/work/evalcfg/tc.json}   # LIBERO-90 の変種は tc_l90.json(r3_tpl_round.sh が渡す)
[ -s "$P/$NAME.json" ] && [ -s "$P/$NAME.txt" ] || { echo "★ $P/$NAME.json / .txt が無い"; exit 1; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export __EGL_VENDOR_LIBRARY_FILENAMES=${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
export PARC_LIBERO=$LP OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -f "$W"/shard_*.txt
awk -v n="$NP" -v d="$W/shard_" '{ print > (d (NR-1) % n ".txt") }' "$P/$NAME.txt"
echo "$(date '+%m/%d %H:%M') 移植 $NAME: $(grep -c . "$P/$NAME.txt") 課題 × $NP 並列 → $OUT"
PIDS=()
for i in $(seq 0 $((NP - 1))); do
  [ -s "$W/shard_$i.txt" ] || continue
  env PARC_REPLAY="$P/$NAME.json" PARC_EVAL=1 PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 PARC_TASKS_ORDER=file \
      PARC_TC="$TCF" PARC_TASKS="$W/shard_$i.txt" PARC_OUT="$OUT" PARC_MODEL_ID="transplant_$NAME" PARC_ROUND=40 \
      PARC_T1_TASKS_CSV="$W/t1csv_$i.csv" PARC_REC_JOINT=1 PYTHONPATH="$LP:$KIT" \
      nice -n 5 "$PY" "$COL" 1 "$(grep -c . "$W/shard_$i.txt")" > "$P/tpl_${NAME}_$i.log" 2>&1 &
  PIDS+=($!)
done
wait "${PIDS[@]}"
"$PY" - "$OUT" <<'PY'
import sys, glob, json, numpy as np
n = s = c = 0
for f in glob.glob(sys.argv[1] + "/*.npz"):
    try:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    except Exception:
        continue
    e = m["episodes"][0]; n += 1; s += bool(e.get("success")) and not e.get("collided"); c += bool(e.get("collided"))
print(f"移植の結果: {n} 本・成功(非衝突){s}・衝突 {c}")
PY
echo "$(date '+%m/%d %H:%M') TPL_DONE $NAME"
