source "$(dirname "$0")/lib.sh"
reset
export FAKE_NMUL=18000
lane e0_train.log LANE=train 'LEGS=r2main r2no90 r2nohr r2mode'
lane e0_eval.log LANE=eval 'LEGS=r2main r2no90 r2nohr r2mode' RUN_AB=0
waitfor 600 $FB/audit/e0_train.log "学習レーン完了" || exit 1
waitfor 600 $FB/audit/e0_eval.log "チェーン完了" || exit 1
echo "=== 本命 r2eb(途中で止める)"
lane e1_train.log LANE=train LEGS=r2eb R2_EPOCH_FROM=r2main FAKE_HANG_AT=60000
waitfor 600 $FB/audit/e1_train.log "FAKE_HANG_AT" || { tail -20 $FB/audit/e1_train.log; exit 1; }
lane e1_eval.log LANE=eval LEGS=r2eb RUN_AB=0
/bin/sleep 8
grep -E "r2eb|--resume|--epochs|★" $FB/audit/e1_train.log | head
grep -E "s65|対応評価|★" $FB/audit/e1_eval.log | head
echo "--- S3 の再開点: $(ls $FB/s3/parc/resume) $(grep -o '"step": [0-9]*' $FB/s3/parc/resume/*/trainer_state.json)"
newinst
lane e2_train.log LANE=train LEGS=r2eb R2_EPOCH_FROM=r2main
lane e2_eval.log LANE=eval LEGS=r2eb RUN_AB=0
waitfor 900 $FB/audit/e2_train.log "学習レーン完了" || { tail -20 $FB/audit/e2_train.log; exit 1; }
waitfor 900 $FB/audit/e2_eval.log "チェーン完了" || { tail -20 $FB/audit/e2_eval.log; exit 1; }
grep -v "^step \|^  disk\|^$\|resume_push\|ckpt_push" $FB/audit/e2_train.log | head -60
