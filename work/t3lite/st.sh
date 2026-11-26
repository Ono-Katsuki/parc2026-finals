#!/bin/zsh
# 11/14 FXSTALLN(止まり続けたら開く)を規則そのもの(RULE4)で有無比較。終わりの印 ST_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite
$S/m4x.sh $S/head_f3.pt g stg10 RULE4=1 FXSTALLN=10
$S/m4x.sh $S/head_f3.pt u stu10 RULE4=1 FXSTALLN=10
$S/m4x.sh $S/head_f3.pt g stg0 RULE4=1 FXSTALLN=0
$S/m4x.sh $S/head_f3.pt u stu0 RULE4=1 FXSTALLN=0
echo "$(date +%H:%M) ST_DONE"
