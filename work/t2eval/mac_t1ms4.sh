#!/bin/zsh
# ★ 11/04 T1 r3t1ms4 14k(Pod の expert_14000)を Mac の T1 memG で。基準 r3t1ms 14k(308/400)は測り済みなので、その重み(work/r3t1ms4/base)を
#   patch_expert_inplace.py でその場で書き換える(前後の digest を MANIFEST と照合)。元に戻すときは HF の zip 73f0344e から。
cd ~/dev/PARC2026_pre
L=work/t2eval/.mac_busy; while [ -f $L ]; do sleep 60; done; echo "t1ms4 $$" > $L
E=work/r3t1ms4/expert_14000
[ -d $E ] || HF_TOKEN=$(cat ~/.hf_token_models) ./venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('HF_MODELS_USER/parc2026-models', repo_type='dataset', allow_patterns='pi/r3/r3t1ms4p/expert_14000/*', local_dir='work/r3t1ms4/dl')" || { echo "★ 取得"; rm -f $L; exit 1; }
[ -d $E ] || { rm -rf $E; mv work/r3t1ms4/dl/pi/r3/r3t1ms4p/expert_14000 $E && rm -rf work/r3t1ms4/dl; }
./venv/bin/python work/t2eval/patch_expert_inplace.py work/r3t1ms4/base $E || { echo "★ 差し込みの照合に失敗"; rm -f $L; exit 1; }
echo "r3t1ms4c14000 (patched $(date))" > work/r3t1ms4/base/CURRENT
MEMG_TASKS=work/t2eval/r3t1m_memE.txt caffeinate -i zsh work/t2eval/mac_memg.sh r3t1ms4c14000_t1 work/r3t1ms4/base
{ echo "== r3t1ms4 14k vs r3t1ms 14k(Mac T1 memG)"; ./venv/bin/python oft_gpu/pair_compare.py work/t2eval/res_r3t1ms4c14000_t1 work/t2eval/res_r3t1msc14000_t1 work/t2eval/r3t1m_memE.txt --names r3t1ms4,r3t1ms 2>&1 | tail -5; } >> work/t2eval/compare.txt
tail -3 work/t2eval/compare.txt
rm -f $L; echo T1MS4_DONE
