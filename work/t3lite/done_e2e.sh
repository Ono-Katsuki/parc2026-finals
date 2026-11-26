#!/bin/zsh
# ★ 11/20 学んだ「終わり」の出力で聞き直すサーバ(work/t3sub_s6d = 提出した s6z + head_d3 + qwen_req)を通しで測る。環境変数は測定用の記録 T3_DBG だけ。
#   (1) 公式 4 課題 × init 10(相手: 人の規則の聞き直し 38/40・聞き直しなし 28/40。差は 2 マグ)
#   (2) cs60 素(相手 s6k_none 54)(3) 学習外 u40 素(相手 s6k_u40 26)= 1 つ運ぶ課題を壊していないか
#   印 DONEE2E_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6d; F=$HOME/dev/PARC2026_final/compe/t3/assets
until ( set -o noclobber; echo "done_e2e $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <EXTRA> <ポート> <試行数>
  P=(); for k in 0 1; do XENV="T3_DBG=$PWD/$S/fxh/$1_$k.dbg" VIS_ONLY="" EXTRA="$4" $S/e2eqx.sh $1_$k $D $2_$k $3 $6 $(($5+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run s6d_off work/t3sub/offb $F/init_files/libero_t3 "" 9071 10
run s6d_none work/t3sub/cs work/t3_gtr_init_h "$B" 9073 2
run s6d_u40 work/t3sub/g17_u40 work/t3_u55_init "$B" 9075 2
echo DONEE2E_DONE
