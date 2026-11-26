#!/bin/zsh
# bake_sub.sh <名前> <出力 policy dir> <base dir> <adapter dir>  : base に adapter を w=1 で焼く(heads は出力 dir に入る)。/tmp から移した写し(10/16 /tmp が掃除された)
cd ~/dev/PARC2026_pre
rm -rf $2; oft/venv/bin/python oft_gpu/soup_from_adapters.py --base $3 --a $4 --b $4 --vendor finals_sub/vendor --out $2 > work/logs/bake_$1.log 2>&1 || { echo "BAKE_FAIL $1"; tail -3 work/logs/bake_$1.log; exit 1; }
ls $2 | head -30; echo "BAKE_OK $1"
