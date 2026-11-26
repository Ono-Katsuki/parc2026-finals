source "$(dirname "$0")/lib.sh"
reset
lane a1_train.log LANE=train 'LEGS=r2main r2no90 r2nohr r2mode' FAKE_HANG_AT=20000
waitfor 120 $FB/audit/a1_train.log "FAKE_HANG_AT" || exit 1
/bin/sleep 3
echo "--- 死ぬ前の ~/data/parc/resume と S3"; ls $FB/home/data/parc/resume/; cat $FB/s3/parc/resume/r2main_s0/trainer_state.json; echo
newinst
lane a2_train.log LANE=train 'LEGS=r2main r2no90 r2nohr r2mode'
waitfor 300 $FB/audit/a2_train.log "学習レーン完了" || { tail -30 $FB/audit/a2_train.log; exit 1; }
grep -v "^step \|^  disk\|^$" $FB/audit/a2_train.log | head -60
