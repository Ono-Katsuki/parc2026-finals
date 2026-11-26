#!/bin/zsh
cd ~/dev/PARC2026_pre; LOCK=work/t2eval/.mac_busy
[ -e $LOCK ] && { echo "★ $LOCK あり"; exit 1; }; echo $$ > $LOCK; trap "rm -f $LOCK" EXIT
zsh work/t3lite/mac_pi90k_u40.sh
