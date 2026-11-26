#!/bin/zsh
# ★ 11/20 06:00 Pod で学習し直した Qwen の LoRA(work/t3lite/<名>_q08)を Mac の通しで元(ft22v)と比べる。nx.sh の後に鍵を取って 1 本ずつ。
#   名ごとに: (0) Mac の遅い経路で物差し(c7_ho 100 枚。Pod の速い経路の答えと同じか)→ (1) 焼き込み bake_<名> → (2) 測定用の写し work/t3sub_s6q_<名>(s6dx の写し・聞き直しなし・記録つき。qwen と qwen_place だけ差し替え)
#   → (3) cs60 全重ね 種 951(相手 xl_c951 32・上限 44)→ (4) u40h 全重ね 種 951(相手 uh_all951)→ (5) cs60 素(相手 54)→ (6) u40h 素(相手 uh_cl)
#   最後に s6e_all2(門つきの枝の全重ねをもう 1 回 = 通しの揺れの見積もり。同じ 3 本が落ちるか)
#   usage: ny.sh <名> [<名> ...]   例: ny.sh ft23a    印 NY_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; Q=Qwen/Qwen3.5-0.8B
for n in "$@"; do [ -f $S/${n}_q08/adapter_model.safetensors ] || { echo "★ LoRA が無い $n"; exit 1; }; done
until ( set -o noclobber; echo "ny $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
xl() {    # xl <名前> <SUB> <課題の前置き> <init> <追加の引数> <ポート>  (聞き直しなし・記録つき)
  for k in 0 1; do rm -f $S/xl/$1_$k.xlog $S/xl/$1_$k.xlog.ans; done
  P=(); for k in 0 1; do PARC_T3_GT_DUMP=$S/xl/$1_gt PARC_T3_GDUMP=$S/xl/$1_$k XENV="T3_NOFIRE=1 T3_XLOG=$PWD/$S/xl/$1_$k.xlog" VIS_ONLY="" EXTRA="$B $5" $S/e2eqx.sh $1_$k $2 $3_$k $4 2 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
for n in "$@"; do
  QV_N=100 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 ./venv/bin/python $S/pod7/qv7.py $Q $S/${n}_q08 $S/fxh/qv_${n}_mac.json $S/c7_ho 2>&1 | grep -a "^c7_\|QV7_DONE\|Error\|Traceback"
  HF_HUB_OFFLINE=1 ./venv/bin/python $S/bake_q.py $S/${n}_q08 $S/bake_$n 2>&1 | tail -2
  [ -f $S/bake_$n/model.safetensors ] || { echo "★ 焼き込みが無い $n"; exit 1; }
  X=work/t3sub_s6q_$n; [ -d $X ] || { cp -R work/t3sub_s6dx $X; ln -sfn $PWD/$S/bake_$n $X/model_weights/qwen; ln -sfn $PWD/$S/bake_$n $X/model_weights/qwen_place; }
  echo "$(date +%H:%M) $n: 写し $(readlink $X/model_weights/qwen) $(readlink $X/model_weights/qwen_place)"
  xl q${n}_c951 $X work/t3sub/cs work/t3_gtr_init_h "--cond-hard --cond-seed 951" 9111
  xl q${n}_u951 $X work/t3sub/g17_u40 work/t3_u55_init_h "--cond-hard --cond-seed 951" 9113
  xl q${n}_ccl $X work/t3sub/cs work/t3_gtr_init_h "" 9115
  xl q${n}_ucl $X work/t3sub/g17_u40 work/t3_u55_init_h "" 9117
done
for k in 0 1; do rm -f $S/fxh/s6e_all2_$k.dbg; done
P=(); for k in 0 1; do XENV="T3_DBG=$PWD/$S/fxh/s6e_all2_$k.dbg" VIS_ONLY="" EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6e_all2_$k work/t3sub_s6e work/t3sub/cs_$k work/t3_gtr_init_h 2 $((9119+k)) > $S/fxh/s6e_all2_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) s6e_all2: $(grep -ah '合計' $S/fxh/s6e_all2_?.out | tr '\n' ' ')"
echo NY_DONE
