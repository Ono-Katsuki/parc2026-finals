#!/bin/zsh
# ★ 11/06 T2 の平均化を別の 60 課題で(先の 40 と重ならない)。素は res_r3t2m4c41000。
cd ~/dev/PARC2026_pre; R=work/t2eval; D=$R/pte; PY=./venv/bin/python
HF_HUB_DISABLE_XET=1 $PY $D/hf_zip_policy.py pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip $D/policy 2>&1 | tail -1
ls -l $D/policy/model.safetensors
MEMG_TASKS=$D/t2_60.txt MEMG_N=60 MEMG_MIN=57 MEMG_TE=10 caffeinate -i zsh $R/mac_memg.sh pteT2w10b $D/policy
$PY oft_gpu/pair_compare.py $R/res_pteT2w10b $R/res_r3t2m4c41000 $D/t2_60.txt --names te,素 2>&1 | tail -5 | tee -a $D/result_t2.txt
echo PTE_T2B_DONE
