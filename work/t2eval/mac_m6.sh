#!/bin/zsh
# ★ 11/04 T2 r3t2m6 12k を Mac の memG で(Pod は見張りの誤りで 22:01 に止まり、判定が 338/400 で止まった)。ディスクが無いので work/r3t1ms4/base(expert 以外は同じ digest ff388e72)の expert を差し替える。
#   T1 r3t1ms4 は HF pi/r3/r3t1ms4p/expert_14000 からいつでも戻せる。照合は patch_expert_inplace.py の MANIFEST。41k の 312 と対で
cd ~/dev/PARC2026_pre; R=work/t2eval; PY=./venv/bin/python; POL=work/r3t1ms4/base
L=$R/.mac_busy; while [ -f $L ]; do sleep 60; done; echo "m6 $$" > $L
E=work/r3t2m6_e12000
[ -f $E/expert.safetensors ] || { HF_TOKEN=$(cat ~/.hf_token_models) HF_HUB_DISABLE_PROGRESS_BARS=1 $PY -c "from huggingface_hub import snapshot_download as s; s('HF_MODELS_USER/parc2026-models',repo_type='dataset',allow_patterns='pi/r3/r3t2m6/expert_12000/*',local_dir='work/_dl6')" 2>&1 | tail -1; mv work/_dl6/pi/r3/r3t2m6/expert_12000 $E; rm -rf work/_dl6; }
$PY $R/patch_expert_inplace.py $POL $E 2>&1 | tail -2 | grep -v Warn || { echo "★ 差し込み"; rm -f $L; exit 1; }
grep -q r3t2m6 $POL/CURRENT || grep -q pi_r3t2m6 $POL/CURRENT || { echo "★ 差し込めていない: $(cat $POL/CURRENT)"; rm -f $L; exit 1; }
caffeinate -i zsh $R/mac_memg.sh r3t2m6c12000 $POL
{ echo "== r3t2m6 12k vs 41k(Mac memG)"; $PY oft_gpu/pair_compare.py $R/res_r3t2m6c12000 $R/res_r3t2m4c41000 $R/r3t2m3_memE.txt --names r3t2m6,41k 2>&1 | tail -5; } | tee -a $R/compare.txt
rm -f $L; echo MAC_M6_DONE
