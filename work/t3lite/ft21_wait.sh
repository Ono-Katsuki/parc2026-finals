#!/bin/zsh
# T2 の手本プールの再生(sim 4 本で 13GB)が終わってから ft21 を始める(同居で swap 10GB・ディスク 0 になった 11/18 2:09)
cd ~/dev/PARC2026_pre || exit 1
until grep -q RT_POOL_DONE work/t2eval/pte/rt/t2d.out 2>/dev/null; do sleep 60; done
exec work/t3lite/ft21.sh
