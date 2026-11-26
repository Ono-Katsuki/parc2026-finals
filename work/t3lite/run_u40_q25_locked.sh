#!/bin/zsh
cd ~/dev/PARC2026_pre
L=work/t2eval/.mac_busy
[ -f $L ] && { echo "★ 使用中: $(cat $L)"; exit 1; }
echo "t3lite u40 q25 $$" > $L
caffeinate -i zsh work/t3lite/mac_t3lite_u40.sh q25 8673 > work/t3lite/mac_u40_q25.log 2>&1
rm -f $L
echo RUN_U40_Q25_DONE >> work/t3lite/mac_u40_q25.log
