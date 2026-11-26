#!/bin/zsh
# ★ 11/20 04:30 xl.sh の残り(xl_u952・xl_c952)を差し替える。根拠: u40 の物差しの init は腕がホームでなく(67/79)、視点の網がその画で 94% 外す(腕をホームへ戻すと 0%)。
#   公式の配布 init は全部ホーム始まり → u40 全重ねは「腕だけホームへ戻した init」(work/t3_u55_init_h・init_home.py)で測り直す。腕がホームでない xl_u952 は取りやめ。
#   xl_c951 の行が出たら xl.sh(pid は引数)を止めて鍵を引き継ぐ(xl.sh は次の run の前に sleep 20 している)。
#   uh_all951 = xl_u951(10/80)と同じ引き・同じ構成(s6dx・聞き直しなし = s6z の動き)で腕だけホーム。uh_cl = 摂動なし(腕そのままの 26/80 と対)。xl_c952 = 「終わり」の枝の学習用(ホーム始まり)。印 XL2_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6dx; OLD=$1
until grep -q "xl_c951:" $S/xl.out 2>/dev/null; do sleep 3; done
ps -p $OLD -o command= | grep -q "xl.sh" && kill $OLD; sleep 5
until ( set -o noclobber; echo "xl2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <追加の引数> <ポート>
  P=(); for k in 0 1; do rm -f $S/xl/$1_$k.xlog $S/xl/$1_$k.xlog.ans; PARC_T3_GT_DUMP=$S/xl/$1_gt PARC_T3_GDUMP=$S/xl/$1_$k XENV="T3_NOFIRE=1 T3_XLOG=$PWD/$S/xl/$1_$k.xlog" VIS_ONLY="" EXTRA="$B $4" $S/e2eqx.sh $1_$k $D $2_$k $3 2 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run uh_all951 work/t3sub/g17_u40 work/t3_u55_init_h "--cond-hard --cond-seed 951" 9097
run uh_cl work/t3sub/g17_u40 work/t3_u55_init_h "" 9093
run xl_c952 work/t3sub/cs work/t3_gtr_init_h "--cond-hard --cond-seed 952" 9095
echo XL2_DONE
