#!/bin/bash
# 復帰データの 2 周目(ユーザーの指示2026-09-07)。ランク表の 201〜400 番目のタスクを新規に、seed 400〜、押しの強さ 0.4(衝突棄却を減らす)
ROOT=/workspace/parc; P=$ROOT/state; K=$ROOT/kit/oft_gpu/rp_kick_collect.sh; L=$P/logs/kick_run.log
export PARC_SEED0=400 PARC_KICK=2,6,0.4 PARC_RIS=0.15 PARC_DIVERSE=1   # 乱しの強さはエピソード毎に散らす
for c in "camera:rank_oft_camera.txt" "objects:rank_pi_objects.txt" "noise:rank_pi_noise.txt" "ris:rank_kick_ris.txt" "background:rank_kick_background.txt"; do
  key=${c%%:*}; tf=${c##*:}
  sed -n 201,400p $P/$tf > $P/kick_tasks_${key}2.txt
  echo "$(date) ${key}2 開始 (200 タスク × 4 ep, サーバ ${NSRV:-3}, seed 400, DIVERSE)" >> $L
  bash $K run ${NSRV:-3} $P/kick_tasks_${key}2.txt $ROOT/pools/pool_kick_$key ${key}2 4 >> $L 2>&1
done
for f in $P/srv_pi_*.pid; do [ -s "$f" ] && kill "$(cat "$f")" 2>/dev/null; done
echo "$(date) KICK_RUN2_DONE" >> $L
