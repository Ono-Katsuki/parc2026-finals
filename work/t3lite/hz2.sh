#!/bin/zsh
# 11/14 hz.sh の後: 上限なしの gtrh 直評価の基準(頭 f3、支えのずれつき)。終わりの印 HZ2_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite
until grep -qa "HZ_DONE" $S/hz.out; do sleep 60; done
$S/m4.sh $S/fxh/head_f3.pt g m4g_f3
echo "$(date +%H:%M) HZ2_DONE"
