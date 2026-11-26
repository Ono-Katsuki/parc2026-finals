#!/bin/bash
# balb の学習(u20)が始まったら、余り GPU で復帰データ(PREROLL+KICK)を π₀.₅ 教師でカテゴリ順に採る。
#   チェーンは KEEP_COLLECT_SERVERS=1 で走るのでサーバは殺されない。balb → risonly の学習中ずっと採り続ける
ROOT=/workspace/parc; P=$ROOT/state; K=$ROOT/kit/oft_gpu/rp_kick_collect.sh; L=$P/logs/kick_run.log
# smoke(kick_smoke2.log): 押し無し 2/4 / 押し+乱し 4/4 で復帰を確認済み(2026-09-07 02:55)
until grep -aq "u20 学習 balb" $P/train_balb.log 2>/dev/null; do sleep 120; done
sleep 300
for c in "camera:rank_oft_camera.txt" "objects:rank_pi_objects.txt" "noise:rank_pi_noise.txt" "ris:rank_kick_ris.txt" "background:rank_kick_background.txt" "light:rank_kick_light.txt"; do
  key=${c%%:*}; tf=${c##*:}
  grep -q "SEQ_DONE" $P/logs/seq.log 2>/dev/null && { echo "$(date) seq 完了後なので $key 以降は中止" >> $L; break; }
  head -200 $P/$tf > $P/kick_tasks_$key.txt
  echo "$(date) $key 開始 (200 タスク × 4 ep, サーバ 3)" >> $L
  bash $K run 3 $P/kick_tasks_$key.txt $ROOT/pools/pool_kick_$key $key 4 >> $L 2>&1
done
for f in $P/srv_pi_*.pid; do [ -s "$f" ] && kill "$(cat "$f")" 2>/dev/null; done
echo "$(date) KICK_RUN_DONE" >> $L
