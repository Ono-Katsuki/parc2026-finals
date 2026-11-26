source "$(dirname "$0")/lib.sh"
export FAKE_NMUL=18000 FAKE_PUSH_SLEEP=0.3 FAKE_COLLECT_SLEEP=0.01
lane f3_train.log LANE=train LEGS=r2eb R2_EPOCH_FROM=r2no90 FAKE_TRAIN_SLEEP=0.1
waitfor 120 $FB/audit/f3_train.log "r2eb_r2no90_s0 step 36864" || { tail $FB/audit/f3_train.log; exit 1; }
lane f3_eval.log LANE=eval LEGS=r2eb RUN_AB=0
waitfor 300 $FB/audit/f3_train.log "r2eb_r2no90_s0 step 78336" || exit 1
newinst
echo "S3: resume=$(ls $FB/s3/parc/resume) $(grep -o '"step": [0-9]*' $FB/s3/parc/resume/*/trainer_state.json) pin=$(cat $FB/s3/parc/r2eb_from.txt) s65=$(ls $FB/s3/parc/stamps | grep r2eb | tr '\n' ' ')"
lane f4_train.log LANE=train LEGS=r2eb R2_EPOCH_FROM=r2no90
/bin/sleep 1
lane f4_eval.log LANE=eval LEGS=r2eb RUN_AB=0
waitfor 900 $FB/audit/f4_train.log "学習レーン完了" || { tail -20 $FB/audit/f4_train.log; exit 1; }
waitfor 900 $FB/audit/f4_eval.log "チェーン完了" || { tail -20 $FB/audit/f4_eval.log; exit 1; }
grep -E "r2eb の元|配合 r2eb|--resume|--epochs" $FB/audit/f4_train.log | head -5
echo "評価: $(grep -o 's65 途中 ckpt 評価: [a-z0-9_]*\|s30 soup r2eb\|公式評価 sub_r2eb / track[0-9]\|zip 方針 r2eb[^→]*\|s75 補助物差し: r2eb' $FB/audit/f4_eval.log | tr '\n' ' ')"
echo "stamps: $(ls $FB/home/data/parc/stamps | grep r2eb | tr '\n' ' ')"
ls -la $FB/home/data/parc/zips $FB/home/data/parc/adapters/r2eb_s0 $FB/home/data/parc/runs/r2eb_s0 2>&1 | head -20
