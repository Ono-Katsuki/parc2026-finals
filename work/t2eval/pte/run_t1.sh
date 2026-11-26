#!/bin/zsh
# ★ 11/05 ユーザーの指示: 毎 step 推論 + 平均化 + 回転 EMA を π(T1 r3t1ms4 14k)に。T1 memG の 40 課題で素と対で比べる。
#   Mac は T1 の照明の一部を黒く描くので、絶対値でなく同じ機械の対で読む。素の 8 手(実は 10 手)の結果は res_r3t1ms4c14000_t1
cd ~/dev/PARC2026_pre; R=work/t2eval; D=$R/pte; PY=./venv/bin/python
until grep -q DL_DONE $D/dl.log; do sleep 20; done
$PY $R/patch_expert_inplace.py $D/policy $D/dl/pi/r3/r3t1ms4p/expert_14000 2>&1 | grep -v Warn | tail -1 | cut -c1-180
rm -rf $D/dl
MEMG_TASKS=$D/t1_40.txt MEMG_N=40 MEMG_MIN=38 MEMG_TE=10 caffeinate -i zsh $R/mac_memg.sh pteT1w10 $D/policy
$PY oft_gpu/pair_compare.py $R/res_pteT1w10 $R/res_r3t1ms4c14000_t1 $D/t1_40.txt --names te,素 2>&1 | tail -5 | tee -a $D/result.txt
echo PTE_T1_DONE
