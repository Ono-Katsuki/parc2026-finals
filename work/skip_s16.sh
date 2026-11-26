#!/bin/zsh
# A/B の倍率 1.6 を省く番人: s16 の評価が始まったら 1 分以内に殺す → ab_scale.sh はそのまま chain10 に進む
while [ ! -e work/eval_t3official9_s16_official.log ]; do sleep 30; done
sleep 20
pkill -f "[s]16_official" && echo "s16 killed $(date '+%m/%d %H:%M')"
