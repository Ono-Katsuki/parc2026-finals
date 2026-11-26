#!/bin/zsh
# ★ 11/18 ft21v が本当か誤差か(ユーザーの指示)。
#  (1) 学習に使ったノイズの写し 289 枚での誤差: ft20v と ft21v(学習した画で当たらないなら「合わせられていない」、当たるなら「評価側と掛かり方が違う」)
#  (2) 別の条件の種(952)で 全重ね・ノイズ を k と ft21v の両方(各 60 本 → 対の本数を倍に)。印 N3_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; PY=./venv/bin/python
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until grep -q N2_DONE $S/e2eq_n2.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "n3 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
for m in ft20v ft21v; do echo "$(date +%H:%M) 写しでの誤差($m)"; QV_OUT=$S/qnz_$m.json MODEL=$PWD/$S/bake_$m MODELP=$PWD/$S/bake_$m $PY $S/qview.py $S/gt_nz_sub 2>&1 | grep -a "^全部\|ノイズ\|Error"; done
run() { P=(); for k in 0 1; do XENV="T3_CAMNET=1" VIS_ONLY="$6" EXTRA="$5" $S/e2eqx.sh $1_$k $7 work/t3sub/$2_$k $3 2 $(($4+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20; }
B="--meta work/t3_train/BENCH.json"; C="$B --cond-hard --cond-seed 952"; H=work/t3_gtr_init_h
run k2_3 cs $H 8901 "$C" "" work/t3sub_k; run n2_3 cs $H 8903 "$C" "" work/t3sub_n; run k2_n cs $H 8905 "$C" noise work/t3sub_k; run n2_n cs $H 8907 "$C" noise work/t3sub_n
echo "$(date +%H:%M) N3_DONE"
