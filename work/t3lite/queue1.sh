#!/bin/zsh
cd ~/dev/PARC2026_pre
L=work/t2eval/.mac_busy; [ -f $L ] && { echo "★ 使用中: $(cat $L)"; exit 1; }
echo "t3lite queue1 $$" > $L
caffeinate -i zsh -c '
zsh work/t3lite/trial.sh q25 feats.pt "" "--qwen Qwen/Qwen2.5-0.5B --epochs 15 --batch 2048 --lr 1e-3"
zsh work/t3lite/trial.sh q35 feats.pt "" "--qwen Qwen/Qwen3.5-0.8B --epochs 15 --batch 2048 --lr 1e-3"
zsh work/t3lite/trial.sh g3q25 feats_g3.pt "--img-feat grid3" "--qwen Qwen/Qwen2.5-0.5B --epochs 15 --batch 2048 --lr 1e-3"
'
rm -f $L; echo QUEUE1_DONE
