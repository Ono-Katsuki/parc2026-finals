#!/bin/zsh
# ★ 11/07 Qwen の次。見当からのずれを制限した測定(制限なしは 1/80・持ち上げ 9)→ 良ければ制限ありで頭 v4 の DAgger
cd ~/dev/PARC2026_pre; D=work/t3lite/mini3b; J=work/t3lite/ground5_ft5_q08_u40.json; L=work/t2eval/.mac_busy
until grep -q DAY2_DONE work/t3lite/day2.log || ! ps aux | grep -q "[d]ay2.sh"; do sleep 30; done
[ -f work/t3lite/ft7_q08/adapter_config.json ] && [ -f work/t3lite/ground7_u40.json ] && [ work/t3lite/ground7_u40.json -nt work/t3lite/ft7_q08/adapter_config.json ] && touch work/t3lite/ground7_ok
while [ -f $L ]; do sleep 30; done; echo "day3 $$" > $L
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
for k in 0 1 2; do SENSE_GATE=.012 SENSE_CLIP=.1 caffeinate -i ./venv/bin/python work/t3lite/mini3.py eval --sense-teacher --ref work/t3lite/refd/dref4.pt --qwen-json $J --shard $k/3 --out $D/cl_$k.json > $D/cl_$k.log 2>&1 & done; wait
rm -f $L; unset PYTHONPATH
[ "$(cat $D/cl_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止"; exit 1; }
R=$(cat $D/cl_*.log | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x; print s*10+l > "/dev/stderr"}' 2>$D/cl_score); echo "制限 10cm: $R"
if [ "$(cat $D/cl_score)" -gt 19 ]; then export SENSE_CLIP=.1; echo 制限ありで学習; else echo 制限なしで学習; fi
zsh work/t3lite/mini4_loop.sh work/t3lite/refd/dref4.pt work/t3lite/mini4 3
