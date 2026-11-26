#!/bin/zsh
# ★ 11/20 13:20 門つきの「終わり」の枝(head_d5D・学習した聞き直し)+ 学習し直した Qwen(ft23b)= 次の LB の候補の形を Mac の対で。
#   きっかけ: ft23b(聞き直しなし)は公式 4 課題で 2 つのマグが素でも全重ねでも 0/10。s6e(元の Qwen)は素 37/40(2 マグ 10/10)・cs60 全重ね 30(相手 32・発火が壊した本なし)。
#   相手(Mac・聞き直しなし・同じ種): qft23b_off951 14/40・qft23b_c951 32/60(2 回)・qft23b_u951 17/80・qft23b_offcl 28/40。
#   写し work/t3sub_s6e_ft23b は測定専用(T3_DBG の行あり・zip にしない)。ny2.sh の後に鍵を取る。印 NE_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6e_ft23b; F=$HOME/dev/PARC2026_final/compe/t3/assets
[ -d $D ] || { cp -R work/t3sub_s6e $D; ln -sfn $PWD/$S/bake_ft23b $D/model_weights/qwen; ln -sfn $PWD/$S/bake_ft23b $D/model_weights/qwen_place; }
[ "$(readlink $D/model_weights/qwen)" = "$PWD/$S/bake_ft23b" ] && [ "$(readlink $D/model_weights/head.pt)" = "$PWD/$S/fxh/head_d5D.pt" ] || { echo "★ 写しの中身が違う"; exit 1; }
until ( set -o noclobber; echo "ne $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <EXTRA> <ポート> <試行数>
  P=(); for k in 0 1; do rm -f $S/fxh/$1_$k.dbg; XENV="T3_DBG=$PWD/$S/fxh/$1_$k.dbg" VIS_ONLY="" EXTRA="$B $4" $S/e2eqx.sh $1_$k $D $2_$k $3 $6 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run e23b_off951 work/t3sub/offb $F/init_files/libero_t3 "--cond-hard --cond-seed 951" 9151 10
run e23b_c951 work/t3sub/cs work/t3_gtr_init_h "--cond-hard --cond-seed 951" 9153 2
run e23b_u951 work/t3sub/g17_u40 work/t3_u55_init_h "--cond-hard --cond-seed 951" 9155 2
run e23b_offcl work/t3sub/offb $F/init_files/libero_t3 "" 9157 10
echo NE_DONE
