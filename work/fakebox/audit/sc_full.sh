source "$(dirname "$0")/lib.sh"
reset
export FAKE_NMUL=18000 FAKE_PUSH_SLEEP=0.3 FAKE_COLLECT_SLEEP=0.01
lane f1_train.log LANE=train 'LEGS=r2main r2no90 r2nohr r2mode' FAKE_TRAIN_SLEEP=0.15
/bin/sleep 1
lane f1_eval.log LANE=eval 'LEGS=r2main r2no90 r2nohr r2mode' RUN_AB=0
waitfor 600 $FB/audit/f1_train.log "s20 学習 r2nohr" || exit 1
waitfor 120 $FB/audit/f1_train.log "r2nohr_s0 step 13824" || exit 1
echo "死ぬ前: stamps=$(ls $FB/home/data/parc/stamps | grep -E 's20|s60' | tr '\n' ' ')"
newinst
echo "S3: stamps=$(ls $FB/s3/parc/stamps | grep -E 's20|s60' | tr '\n' ' ') resume=$(ls $FB/s3/parc/resume)"
lane f2_train.log LANE=train 'LEGS=r2main r2no90 r2nohr r2mode'
/bin/sleep 1
lane f2_eval.log LANE=eval 'LEGS=r2main r2no90 r2nohr r2mode' RUN_AB=0
waitfor 900 $FB/audit/f2_train.log "学習レーン完了" || { tail -20 $FB/audit/f2_train.log; exit 1; }
waitfor 900 $FB/audit/f2_eval.log "チェーン完了" || { tail -20 $FB/audit/f2_eval.log; exit 1; }
echo "2 回目の学習: $(grep -o 's20 学習 r2[a-z0-9]*' $FB/audit/f2_train.log | tr '\n' ' ') / $(grep -o '前回の再開点から続ける\|--resume: step [0-9]*' $FB/audit/f2_train.log | tr '\n' ' ')"
echo "2 回目の評価: $(grep -o 's30 soup r2[a-z0-9]*\|s65 途中 ckpt 評価: [a-z0-9_]*' $FB/audit/f2_eval.log | tr '\n' ' ')"
echo "stamps: $(ls $FB/home/data/parc/stamps | grep -E 's20|s60|hfup' | tr '\n' ' ')"
