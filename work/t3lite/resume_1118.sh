#!/bin/zsh
# ★ 11/18 14:15 Mac の再起動(14:04)からの並べ直し。種類の網 kind4 の学習 → (camd3 と cam_net5 は別の台本)→ 名前分岐なしの gtrh を取り直し。印 P_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
( until ( set -o noclobber; echo "kind4 $$" > $L ) 2>/dev/null; do sleep 20; done
  ./venv/bin/python $S/kind_net2.py --ref work/t3sub_k/model_weights/yaw.pt --per 3000 --epochs 120 --seed 0 --out $S/kindd/kind4_s0.pt > $S/kindd/kind4_s0.out 2>&1; rm -f $L; echo "$(date +%H:%M) KIND4_DONE" >> $S/e2eq_p.out )
until grep -q CAMNET5_DONE $S/cam_net5.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "p2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do XENV="" VIS_ONLY="" EXTRA="--meta work/t3_train/BENCH.json" $S/e2eqx.sh p_gh_$k work/t3sub_p work/t3sub/g17_gh_$k work/t3_gtr_init_h 2 $((8923+k)) > $S/fxh/p_gh_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) p_gh: $(grep -ah '合計' $S/fxh/p_gh_?.out | tr '\n' ' ')" >> $S/e2eq_p.out; echo "$(date +%H:%M) P_DONE" >> $S/e2eq_p.out
