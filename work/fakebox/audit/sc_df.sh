source "$(dirname "$0")/lib.sh"
reset
export FAKE_PUSH_SLEEP=0.5 FAKE_COLLECT_SLEEP=0.02 FAKE_TRAIN_SLEEP=0.3
lane df_eval.log LANE=eval 'LEGS=r2main r2no90 r2nohr r2mode' RUN_AB=0
/bin/sleep 2
lane df_train.log LANE=train 'LEGS=r2main r2no90 r2nohr r2mode'
waitfor 600 $FB/audit/df_train.log "学習レーン完了" || exit 1
waitfor 900 $FB/audit/df_eval.log "チェーン完了" || { tail -30 $FB/audit/df_eval.log; exit 1; }
echo "--- stamps"; ls $FB/home/data/parc/stamps | tr '\n' ' '; echo
echo "--- results"; ls $FB/home/data/parc/results
echo "--- 同時に走った push があるか(start/end の入れ子)"; awk '/start/{n++; if(n>1) print "OVERLAP at", $0} /end/{n--}' $FB/push.log | head
