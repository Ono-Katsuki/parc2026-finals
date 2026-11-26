#!/bin/zsh
# ★ 11/08 近距離補正器 near1 を dref4 の後ろに重ねて、縁つまみの規則(測定専用)で day9 の 2/80・近の誤差 2.1cm と比べる
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini8; mkdir -p $D; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day11 $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 NEAR=work/t3lite/refd/near1.pt
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/rule_$k.json > $D/rule_$k.log 2>&1 & done; wait
[ "$(cat $D/rule_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止"; exit 1; }
echo "規則(縁つまみ)+ dref4 + near1 + Qwen:"; sum $D/rule_*.log; grep -h "成功 True" $D/rule_*.log | cut -c1-100 || true
grep -ho "近の誤差 [-0-9.]*" $D/rule_*.log | awk '$2>=0{print $2}' | sort -n | awk '{a[NR]=$1} END{print "近の誤差(m) 中央", a[int(NR/2)+1], "件", NR}'
echo DAY11_DONE
