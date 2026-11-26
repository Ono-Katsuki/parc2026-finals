#!/bin/zsh
# ★ 11/09 Qwen の答えの比べ: ft7(ground8)/ ft10(ground10、置く 5.9→3.9cm・掴む 3.2→4.0cm)/ 掴むは ft7・置くは ft10(ground810)。頭は headph の head_p0
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini17
until grep -qE "HEADPH_DONE|停止" work/t3lite/headph.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "qcmp $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1
unset BOW BOW_ZERO RIM RIM_SIDE NEAR
for g in ground10 ground810; do
  for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $D/head_p0.pt --qwen-json work/t3lite/${g}_u40.json --shard $k/3 --out $D/q_${g}_$k.json > $D/q_${g}_$k.log 2>&1 & done; wait
  [ "$(cat $D/q_${g}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止 $g"; exit 1; }
  cat $D/q_${g}_*.log | grep EVAL_DONE | awk -v g=$g '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "頭 p0 + " g ": 成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
  $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/q_${g}_?.json'))),[]); print('  ep0',sum(r['success'] for r in R if r['ep']==0),'/40')"
done
echo QCMP_DONE
