#!/bin/zsh
# 10/04 夜: π 自身の Mac 走行(pool_mac_t12_pi / _pi_rb)に物の位置の注釈(補助課題の答え)を付ける。成功のみ・言葉カテゴリ除外・3 本並列。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PARC_EVAL=0
for k in 0 1 2; do
  ( for pool in pool_mac_t12_pi pool_mac_t12_pi_rb; do
      ./venv/bin/python work/annotate_replay.py --pools work/$pool --out work/${pool}_objpos --workdir /tmp/annot_wd_pi_$k \
        --shard $k/3 --success-only --skip-cats "Language Instructions" > work/logs/annot_${pool}_$k.log 2>&1
    done; echo "WORKER_DONE $k" >> work/logs/annot_pi_overnight.log ) &
done
wait
echo "ANNOT_PI_DONE $(date '+%m/%d %H:%M')" >> work/logs/annot_pi_overnight.log
