#!/bin/zsh
# ★ 11/03 上限の試しのやり直し(目標の位置は /oracle の窓口で渡す。前の q25goal は公式の通信部品に目標を落とされていた = 目標なしの対照)
cd ~/dev/PARC2026_pre
until grep -q QUEUE6_DONE work/t3lite/queue6.log 2>/dev/null; do sleep 30; done
L=work/t2eval/.mac_busy; [ -f $L ] && { echo "★ 使用中: $(cat $L)"; exit 1; }
echo "t3lite queue7 $$" > $L
caffeinate -i env PARC_ORACLE_GOAL=1 zsh work/t3lite/trial2.sh q25goalOR feats.pt '' '' '' q25goal
rm -f $L; echo QUEUE7_DONE
