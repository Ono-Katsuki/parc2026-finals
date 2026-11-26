source "$(dirname "$0")/lib.sh"
reset
lane q1_train.log LANE=train 'LEGS=r2main' FAKE_HANG_AT=20000
waitfor 120 $FB/audit/q1_train.log "FAKE_HANG_AT" || exit 1
/bin/sleep 2
newinst; : > $FB/push.log
lane q2_train.log LANE=train 'LEGS=r2main' FAKE_PULL_SLEEP=8
/bin/sleep 3
lane q2_eval.log LANE=eval 'LEGS=r2main' RUN_AB=0 FAKE_PULL_SLEEP=8
waitfor 300 $FB/audit/q2_train.log "学習レーン完了" || exit 1
waitfor 300 $FB/audit/q2_eval.log "チェーン完了" || exit 1
grep "data-pull" $FB/push.log
