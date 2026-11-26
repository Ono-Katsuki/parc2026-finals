#!/bin/zsh
# ★ 11/20 夜 T2 の手本(dgte_t2sm2 5,713 本)の作り直しを通しで: 梯子(8 段・T1 と同じ引数)→ 均す鎖(σ3.5 → 3.0 → 2.5)。
#   どちらの台本も Mac の重い仕事の鍵(work/t2eval/.mac_busy)を自分で待って取る → T1 の鎖が終わってから始まる。強く均す後段(rt_smhi_run.sh)は段 A の結果を見てから別に打つ。
#   usage: nohup work/t2eval/pte/rt_t2all.sh > work/t2eval/pte/rt/t2L.all 2>&1 < /dev/null &   印 RT_T2ALL_DONE
cd ~/dev/PARC2026_pre || exit 1; R=work/t2eval/pte/rt
[ -f $R/pairs.json ] && [ ! -f $R/pairs_t2trial.json ] && cp $R/pairs.json $R/pairs_t2trial.json   # 11/20 の試し(120 対)の一覧を残す
PARC_REPLAY_HOLD=80 RT_NS=6 work/t2eval/pte/rt_ladder.sh t2 t2L work/t12demo/t2/dgte_t2sm2 '--eps 0.06 --vmax 0.0125' '--contact 0.7 --eps 0.06 --vmax 0.0125' '--eps 0.06' '' '--contact 0.7' '--contact 0.85 --cpad 10' '--pre 6 --post 4' '--eps 0.10' > $R/t2L.ladder 2>&1 < /dev/null
grep -aq 'RT_LADDER_DONE t2L' $R/t2L.ladder || { echo "$(date +%H:%M) ★ 梯子が終わりの印まで行っていない → 鎖は打たない"; exit 1; }
echo "$(date +%H:%M) 梯子おわり: $(grep -a '作り直し済み' $R/t2L.ladder | tail -1)"
RT_NS=6 work/t2eval/pte/rt_smchain2.sh t2 t2L > $R/t2L.smchain2 2>&1 < /dev/null
grep -aq 'RT_SMCHAIN_DONE t2L' $R/t2L.smchain2 || { echo "$(date +%H:%M) ★ 鎖が終わりの印まで行っていない"; exit 1; }
echo "$(date +%H:%M) RT_T2ALL_DONE"
