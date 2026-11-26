#!/bin/zsh
cd ~/dev/PARC2026_pre
zsh /tmp/te_full.sh gvta5 PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15 PARC_IMG_TAVG=0.5
zsh /tmp/te_full.sh gvmed3 PARC_GROOVE=1 PARC_GV_MU=1.0 PARC_GV_EPS=0.15 PARC_IMG_MED=3
until [ ! -e ~/Downloads/sub_t1_gvss_lb.zip ]; do sleep 60; done
zsh /tmp/bake_sub.sh t2 /tmp/bake_t2 /tmp/r1model work/adapters_sub/adapters/r2t1sel_pod/ckpt_18000 > /tmp/bake_t2.out 2>&1
python3 /tmp/build_sub2.py /tmp/bake_t2 finals_gvss/policy_server.py ~/Downloads/sub_t2_gvss_lb.zip >> /tmp/bake_t2.out 2>&1 && unzip -tq ~/Downloads/sub_t2_gvss_lb.zip >> /tmp/bake_t2.out 2>&1 && echo T2ZIP_READY >> /tmp/bake_t2.out
echo TE_Q25_DONE
