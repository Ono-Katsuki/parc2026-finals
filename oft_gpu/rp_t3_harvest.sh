#!/bin/bash
# Pod の CPU で T3 の復帰入り手続き採取(ユーザー指示 09/07)。
#   f5x の学習(u20)が始まったら、4 タスク × (RIS ±0.15 / ±0.25) の 8 ジョブを 6 並列で(各 25 配置 × 24 本 = 600 試行)。
#   出力 pools/pool_t3_kick_rp/<tag>/。Mac の pool_t3_kick_* と同じ形式(seed は 201〜208 で Mac と重ねない)
ROOT=/workspace/parc; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; P=$ROOT/state; PY=/workspace/venv_parc/bin/python
OUT=$ROOT/pools/pool_t3_kick_rp; L=$P/logs/t3_harvest.log; mkdir -p "$OUT" "$P/logs"
until grep -aq "u20 学習 f5x" $P/train_f5x.log 2>/dev/null; do sleep 120; done
sleep 120
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" PARC_FIN="$ROOT/finrepo"
[ -e /usr/lib/x86_64-linux-gnu/libEGL.so.1 ] || apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 > /dev/null 2>&1
G=$KIT/work/pool_t3_official/grasp_poses_v2.json
echo "$(date) T3 採取開始 (8 ジョブ / 6 並列)" >> $L
# ★ 番犬(ユーザー指示): f5x の秒/step が 0.65 超(単独 0.50)を 2 回続けたら採取を全部止める
( bad=0; while :; do sleep 300
    v=$(grep -aho "[0-9.]*秒/step" $P/logs/train_f5x.log 2>/dev/null | tail -1 | tr -d "秒/step")
    [ -n "$v" ] && { if [ "$(echo "$v > 0.65" | bc -l)" = 1 ]; then bad=$((bad+1)); else bad=0; fi; }
    if [ "$bad" -ge 2 ]; then echo "$(date) 番犬: f5x が ${v} 秒/step に低下 → T3 採取を中止" >> $L; for q in $(pgrep -f "rh_official.py"); do kill $q; done; touch $P/T3_HARVEST_KILLED; exit 0; fi
    pgrep -f "rh_official.py" >/dev/null || exit 0
  done ) &
WD=$!
job() { tag=$1; shift; "$PY" $KIT/work/rh_official.py --goal-jitter 0.5 --grasp-json $G --pool-human $KIT/work/pool_human --inits 25 --eps-per-init 24 --out $OUT/$tag "$@" > $P/logs/t3h_$tag.log 2>&1; echo "$(date) $tag: $(grep -a '→ 成功' $P/logs/t3h_$tag.log | cut -c1-40 | tr '\n' ' ')" >> $L; }
export -f job; export PY KIT G OUT P L
printf '%s\n' \
  "soup_a --tasks alphabet_soup --jitter 0.03 --ris 0.15 --kick 2,6,0.5 --seed 201" \
  "soup_b --tasks alphabet_soup --jitter 0.04 --ris 0.25 --grasp-jitter 0.008 --kick 3,6,0.5 --seed 202" \
  "redmug_a --tasks red_mug --jitter 0.03 --ris 0.15 --kick 2,6,0.5 --seed 203" \
  "redmug_b --tasks red_mug --jitter 0.04 --ris 0.25 --kick 3,6,0.5 --seed 204" \
  "twomugs_a --tasks two_mugs --jitter 0.03 --ris 0.15 --kick 2,6,0.5 --seed 205" \
  "twomugs_b --tasks two_mugs --jitter 0.04 --ris 0.25 --kick 3,6,0.5 --seed 206" \
  "book_a --tasks yellow_book --jitter 0.03 --ris 0.15 --kick 2,6,0.5 --seed 207" \
  "book_b --tasks yellow_book --jitter 0.04 --ris 0.25 --kick 3,6,0.5 --seed 208" \
  | xargs -P 6 -I{} bash -c 'job {}'
kill $WD 2>/dev/null
echo "$(date) T3_HARVEST_DONE$( [ -f $P/T3_HARVEST_KILLED ] && echo '(番犬で中止)')" >> $L
