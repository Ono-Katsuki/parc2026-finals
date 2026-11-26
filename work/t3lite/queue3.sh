#!/bin/zsh
cd ~/dev/PARC2026_pre
until grep -q QUEUE2_DONE work/t3lite/queue2.log 2>/dev/null; do sleep 30; done
L=work/t2eval/.mac_busy; [ -f $L ] && { echo "★ 使用中: $(cat $L)"; exit 1; }
echo "t3lite queue3 $$" > $L
caffeinate -i zsh work/t3lite/trial.sh g3q25 feats_g3.pt '--img-feat grid3' '--qwen Qwen/Qwen2.5-0.5B --epochs 15 --batch 2048 --lr 1e-3'
rm -f $L; echo QUEUE3_DONE
