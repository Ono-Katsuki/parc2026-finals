#!/bin/zsh
cd ~/dev/PARC2026_pre
until grep -q QUEUE1_DONE work/t3lite/queue1.log 2>/dev/null; do sleep 30; done
L=work/t2eval/.mac_busy; [ -f $L ] && { echo "★ 使用中: $(cat $L)"; exit 1; }
echo "t3lite queue2 $$" > $L
B="--qwen Qwen/Qwen2.5-0.5B --epochs 15 --batch 2048 --lr 1e-3"
caffeinate -i zsh -c "
zsh work/t3lite/trial.sh q25grip feats.pt '' '$B --state-keep grip'
zsh work/t3lite/trial.sh g3q25grip feats_g3.pt '--img-feat grid3' '$B --state-keep grip'
zsh work/t3lite/trial.sh g3q25n3 feats_g3.pt '--img-feat grid3' '$B --feat-noise 0.3'
"
rm -f $L; echo QUEUE2_DONE
