#!/bin/zsh
cd ~/dev/PARC2026_pre
until grep -q QUEUE7_DONE work/t3lite/queue7.log 2>/dev/null; do sleep 30; done
L=work/t2eval/.mac_busy; [ -f $L ] && { echo "★ 使用中: $(cat $L)"; exit 1; }
echo "t3lite queue5 $$" > $L
B="--qwen Qwen/Qwen2.5-0.5B --batch 2048 --lr 1e-3"
caffeinate -i zsh -c "
zsh work/t3lite/trial2.sh q25h256 feats.pt '' '$B --epochs 15 --hidden 256'
zsh work/t3lite/trial2.sh q25e5 feats.pt '' '$B --epochs 5'
"
rm -f $L; echo QUEUE5_DONE
