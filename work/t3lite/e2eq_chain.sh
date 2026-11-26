#!/bin/zsh
# 11/15 聞き直し Qwen 入りの t3sub_g を通しで: 公式 4 課題 × 10 → u40 → gtrh(1 サーバずつ直列)。印 CHAIN_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite; F=$HOME/dev/PARC2026_final/compe/t3/assets
until ( set -o noclobber; echo "e2eq $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
$S/e2eq.sh rq_off work/t3sub_g work/t3sub/off4 $F/init_files/libero_t3 10 8791
echo "$(date +%H:%M) CHAIN_DONE"
