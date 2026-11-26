#!/bin/zsh
# ★ 11/19 22:25 kind7 の次(提出した形 = s6 + kind6・聞き直しなし の測定用写し work/t3sub_s6k で):
#   (1) 全重ねの上限: 掴み方の値を s6k の摂動なしの回の値に差し替え(T3_GFIX)。相手 s6k_all 32。打ち止めの判断用
#   (2) 学習外 u40 80 本の 素 と 全重ね(掴み方の記録つき)。隠し課題に近い物差しの基準を取る(型ごとの失敗分けの元)
#   印 NXT_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6k
until grep -q "K7_DONE\|★" $S/k7.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "nxt1119 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <課題の前置き> <init> <XENV の追加(k は %k)> <EXTRA> <ポート> <VIS_ONLY>
  P=(); for k in 0 1; do XENV="T3_CAMNET=1 T3_REQ=0 T3_GLOG=$PWD/$S/fxh/$1_$k.glog ${4//\%k/$k}" VIS_ONLY="$7" EXTRA="$5" $S/e2eqx.sh $1_$k $D $2_$k $3 2 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run s6kx_all work/t3sub/cs work/t3_gtr_init_h "T3_GFIX=$PWD/$S/fxh/s6k_none_%k.glog" "$B --cond-hard --cond-seed 951" 9061 ""
run s6k_u40 work/t3sub/g17_u40 work/t3_u55_init "" "$B" 9063 ""
run s6k_u40_3 work/t3sub/g17_u40 work/t3_u55_init "" "$B --cond-hard --cond-seed 951" 9065 ""
echo NXT_DONE
