#!/bin/bash
# Pod の CPU で T3 の速いデモ採取(mag-scale 1.5/2.0、時間切れ対策 2026-09-08)。元は rp_t3_harvest.sh(ユーザー指示 09/07)。
#   f5x の学習(u20)が始まったら、4 タスク × (RIS ±0.15 / ±0.25) の 8 ジョブを 6 並列で(各 25 配置 × 24 本 = 600 試行)。
#   出力 pools/pool_t3_kick_rp/<tag>/。Mac の pool_t3_kick_* と同じ形式(seed は 201〜208 で Mac と重ねない)
ROOT=/workspace/parc; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; P=$ROOT/state; PY=/workspace/venv_parc/bin/python
OUT=$ROOT/pools/pool_t3_fast_rp; L=$P/logs/t3_fast.log; mkdir -p "$OUT" "$P/logs"
true
sleep 120
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" PARC_FIN="$ROOT/finrepo"
[ -e /usr/lib/x86_64-linux-gnu/libEGL.so.1 ] || apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 > /dev/null 2>&1
G=$KIT/work/pool_t3_official/grasp_poses_v2.json
echo "$(date) T3 速いデモ採取開始 (8 ジョブ / 6 並列)" >> $L
# ★ 番犬(ユーザー指示): f5x の秒/step が 0.65 超(単独 0.50)を 2 回続けたら採取を全部止める
( bad=0; while :; do sleep 300
    v=$(grep -aho "[0-9.]*秒/step" $P/logs/train_f5x.log 2>/dev/null | tail -1 | tr -d "秒/step")
    [ -n "$v" ] && { if [ "$(echo "$v > 0.65" | bc -l)" = 1 ]; then bad=$((bad+1)); else bad=0; fi; }
    if [ "$bad" -ge 2 ]; then echo "$(date) 番犬: f5x が ${v} 秒/step に低下 → T3 採取を中止" >> $L; for q in $(pgrep -f "rh_official.py"); do kill $q; done; touch $P/T3_FAST_KILLED; exit 0; fi
    pgrep -f "rh_official.py" >/dev/null || exit 0
  done ) &
WD=$!
job() { tag=$1; shift; "$PY" $KIT/work/rh_official.py --goal-jitter 0.5 --grasp-json $G --pool-human $KIT/work/pool_human --inits 25 --eps-per-init 24 --out $OUT/$tag "$@" > $P/logs/t3h_$tag.log 2>&1; echo "$(date) $tag: $(grep -a '→ 成功' $P/logs/t3h_$tag.log | cut -c1-40 | tr '\n' ' ')" >> $L; }
export -f job; export PY KIT G OUT P L
printf '%s\n' \
  "soup_m15 --tasks alphabet_soup --jitter 0.03 --mag-scale 1.5 --seed 311" \
  "soup_m20 --tasks alphabet_soup --jitter 0.03 --mag-scale 2.0 --seed 312" \
  "redmug_m15 --tasks red_mug --jitter 0.03 --mag-scale 1.5 --seed 313" \
  "redmug_m20 --tasks red_mug --jitter 0.03 --mag-scale 2.0 --seed 314" \
  "twomugs_m15 --tasks two_mugs --jitter 0.03 --mag-scale 1.5 --seed 315" \
  "twomugs_m20 --tasks two_mugs --jitter 0.03 --mag-scale 2.0 --seed 316" \
  "book_m15 --tasks yellow_book --jitter 0.03 --mag-scale 1.5 --seed 317" \
  "book_m20 --tasks yellow_book --jitter 0.03 --mag-scale 2.0 --seed 318" \
  | xargs -P 6 -I{} bash -c 'job {}'
kill $WD 2>/dev/null
echo "$(date) T3_FAST_DONE$( [ -f $P/T3_FAST_KILLED ] && echo '(番犬で中止)')" >> $L
