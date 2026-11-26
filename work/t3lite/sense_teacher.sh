#!/bin/zsh
cd ~/dev/PARC2026_pre; D=work/t3lite/mini3b; J=work/t3lite/ground5_ft5_q08_u40.json
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
sum() { eval cat $1 | grep -E 'EVAL_DONE|Traceback' | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for k in 0 1 2; do caffeinate -i ./venv/bin/python work/t3lite/mini3.py eval --sense-teacher --ref work/t3lite/refd/${REF:-dref2}.pt --goal-noise 0.03 --shard $k/3 --out $D/st${REF:-dref2}_n3_$k.json > $D/st${REF:-dref2}_n3_$k.log 2>&1 & done; wait; echo "補正器 + 先生の規則 [見当 σ3cm]:"; sum "$D/st${REF:-dref2}_n3_*.log"
for k in 0 1 2; do caffeinate -i ./venv/bin/python work/t3lite/mini3.py eval --sense-teacher --ref work/t3lite/refd/${REF:-dref2}.pt --qwen-json $J --shard $k/3 --out $D/st${REF:-dref2}_q_$k.json > $D/st${REF:-dref2}_q_$k.log 2>&1 & done; wait; echo "補正器 + 先生の規則 [Qwen]:"; sum "$D/st${REF:-dref2}_q_*.log"
echo SENSE_TEACHER_DONE
