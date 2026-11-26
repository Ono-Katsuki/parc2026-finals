#!/bin/zsh
cd ~/dev/PARC2026_pre
until grep -q QUEUE3_DONE work/t3lite/queue3.log 2>/dev/null; do sleep 30; done
L=work/t2eval/.mac_busy; [ -f $L ] && { echo "★ 使用中: $(cat $L)"; exit 1; }
echo "t3lite queue4 $$" > $L
caffeinate -i zsh -c "
zsh work/t3lite/trial2.sh q25ens feats.pt '' '' '--exec-n 0' q25
zsh work/t3lite/trial2.sh q25ex4 feats.pt '' '' '--exec-n 4' q25
"
rm -f $L; echo QUEUE4_DONE
