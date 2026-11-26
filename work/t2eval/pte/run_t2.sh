#!/bin/zsh
# ★ 11/05 ユーザーの指示: T1 と同じ平均化を T2 r3t2m4 41k で。memG の 40 課題、素は res_r3t2m4c41000(同じ Mac)。重みは提出 zip から取り出す(手元の素の結果と同じビット)。
cd ~/dev/PARC2026_pre; R=work/t2eval; D=$R/pte; PY=./venv/bin/python
HF_HUB_DISABLE_XET=1 $PY $D/hf_zip_policy.py pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip $D/policy 2>&1 | tail -8 | cut -c1-160
ls -l $D/policy/model.safetensors
MEMG_TASKS=$D/t2_40.txt MEMG_N=40 MEMG_MIN=38 MEMG_TE=10 caffeinate -i zsh $R/mac_memg.sh pteT2w10 $D/policy
$PY oft_gpu/pair_compare.py $R/res_pteT2w10 $R/res_r3t2m4c41000 $D/t2_40.txt --names te,素 2>&1 | tail -5 | tee -a $D/result_t2.txt
echo PTE_T2_DONE
