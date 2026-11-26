#!/bin/zsh
# 11/14 qft16: ft15k(什器 660 例 + 忘れ止め 600)は u40 の掴む点を一部忘れた(フライパン 5→10cm・通し 29→25、頭だけ替えた直評価は 27 vs 26 で頭は無実)。
#   → ft13k から 什器 gt_fx 660 + gt_fx2 1430 と 掴んで置く gt_cover 1944 + gt_cad 388 + gt_off 160 を同格の学習例に、忘れ止め 600 で 1 周 → ft16k。
#   → 什器の点(fx_qeval16.json)・t3sub_g へ焼き込み・u40 の答え ground16_u40.json・頭 f3 で u40 直評価(m4u_16)。出力 work/t3lite/qft16.out、終わりの印 QFT16_DONE
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
PY=./venv/bin/python; S=work/t3lite; X=work/t3sub_g; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "qft16 $$" > $L ) 2>/dev/null; do sleep 20; done
die() { echo "$(date +%H:%M) 停止: $1"; rm -f $L; exit 1; }
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
[ $(free) -ge 6 ] || die "空きが 6GB 未満"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
if ! grep -q FT_DONE $S/ft16k_q08.log 2>/dev/null; then
  caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft16k_q08 --epochs 1 --lr 1e-4 --resume $S/ft13k_q08 --data $S/gt_fx,$S/gt_fx2,$S/gt_cover,$S/gt_cad,$S/gt_off --replay $S/gt_pool,$S/gt_train,$S/gt_t3d --replay-n 600 > $S/ft16k_q08.log 2>&1 < /dev/null
  grep -q FT_DONE $S/ft16k_q08.log || die "学習 ft16k"
fi
echo "$(date +%H:%M) ft16k: $(grep '学習の例' $S/ft16k_q08.log | cut -c1-120) $(grep 'step' $S/ft16k_q08.log | tail -1 | cut -c1-80)"
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2
$PY $S/fx_qeval.py $S/ft16k_q08 --gt $S/gt_fx_r --out $S/fx_qeval16.json > $S/fx_qeval16.log 2>&1 < /dev/null || die "什器の点の評価"
tail -4 $S/fx_qeval16.log | cut -c1-250
[ $(free) -ge 4 ] || die "空きが 4GB 未満(焼き込み前)"
if [ ! -f $X/model_weights/qwen/.ft16k ]; then
  echo "$(date '+%Y-%m-%d %H:%M') 削除(Mac) $X/model_weights/qwen(1.7GB・ft15k の焼き込み・bake_q.py $S/ft15k_q08 で作り直せる)— 理由: ft16k の焼き込みに置き換え" >> records/2026-10-07/deletion_ledger_hf.txt
  rm -rf $X/model_weights/qwen
  $PY $S/bake_q.py $S/ft16k_q08 $X/model_weights/qwen 2>&1 | grep -q BAKE_DONE || die "焼き込み"
  touch $X/model_weights/qwen/.ft16k
fi
env SUB=$X LIST=work/evalcfg/t3_u40.txt BDDL=work/t3_u55 INIT=work/t3_u55_init $PY $S/qwen_gtr.py $S/ground16_u40.json > $S/ground16_u40.log 2>&1 < /dev/null; grep -q QWEN_GTR_DONE $S/ground16_u40.log || die "u40 の答え"
$PY - <<'PYEOF'
import json, numpy as np
for f in ("ground13_u40.json", "ground16_u40.json"):
    G = json.load(open("work/t3lite/" + f)); pk = [g["pick_xy"] * 100 for g in G]
    print(f"{f} n {len(G)} 掴む 中央 {np.median(pk):.1f}cm 2.5cm超 {sum(x > 2.5 for x in pk)} 5cm超 {sum(x > 5 for x in pk)}", flush=True)
PYEOF
rm -f $L
$S/m4.sh $S/fxh/head_f3.pt u m4u_16 $S/ground16_u40.json || die "u40 直評価"
echo "$(date +%H:%M) QFT16_DONE"
