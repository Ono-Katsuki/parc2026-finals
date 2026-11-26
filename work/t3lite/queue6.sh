#!/bin/zsh
# ★ 11/03 上限の試し: 掴む物・置き場所の本当の位置を教えたら、学習外の課題(u40)で寄れるか。寄れるなら Qwen3.5 に位置を当てさせる価値がある
cd ~/dev/PARC2026_pre
until grep -q QUEUE4_DONE work/t3lite/queue4.log 2>/dev/null; do sleep 30; done
L=work/t2eval/.mac_busy; [ -f $L ] && { echo "★ 使用中: $(cat $L)"; exit 1; }
echo "t3lite queue6 $$" > $L
B="--qwen Qwen/Qwen2.5-0.5B --batch 2048 --lr 1e-3 --epochs 15"
caffeinate -i env PARC_ORACLE_GOAL=1 zsh work/t3lite/trial2.sh q25goal feats.pt '' "$B --goal"
rm -f $L; echo QUEUE6_DONE
