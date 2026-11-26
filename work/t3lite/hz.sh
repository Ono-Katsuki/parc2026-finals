#!/bin/zsh
# 11/14 上限 .35 を「閉じる指令の間だけ」にした形: 通し(t3sub_h → hz17)→ 直評価で支えのずれ(m4z: 頭 f3、u40・gtrh)。終わりの印 HZ_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite
$S/e2eg.sh work/t3sub_h hz17 u40 gh fx
$S/m4z.sh $S/head_f3.pt u m4zu
$S/m4z.sh $S/head_f3.pt g m4zg
echo "$(date +%H:%M) HZ_DONE"
