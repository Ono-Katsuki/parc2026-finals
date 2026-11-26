source "$(dirname "$0")/lib.sh"
reset
lane b0_train.log LANE=train 'LEGS=r2main r2no90'
waitfor 300 $FB/audit/b0_train.log "学習レーン完了" || exit 1
# b1: 評価レーンを t1r の途中で殺す(t2 は済み)
lane b1_eval.log LANE=eval 'LEGS=r2main r2no90' RUN_AB=0 FAKE_COLLECT_SLEEP=0.05
waitfor 300 $FB/audit/b1_eval.log "対応評価: r2main_t1r" || exit 1
/bin/sleep 2; echo "t1r 途中の npz: $(ls $FB/work/eval_r2main_t1r/*.npz 2>/dev/null | wc -l)"
echo "--- S3 の印(死ぬ前): $(ls $FB/s3/parc/stamps | grep s60 | tr '\n' ' ')"
newinst
lane b2_eval.log LANE=eval 'LEGS=r2main r2no90' RUN_AB=0
waitfor 300 $FB/audit/b2_eval.log "チェーン完了" || { tail -20 $FB/audit/b2_eval.log; exit 1; }
grep -E "s30|対応評価|評価は済み|port|★" $FB/audit/b2_eval.log | head -20
# b3: 焼きの途中で殺す
echo "=== 焼きの途中"
rm -f $FB/home/data/parc/stamps/s60_t12_r2no90_*; rm -rf $FB/home/data/parc/results/eval_r2no90_*; FAKE_PUSH_SLEEP=0 parc-home-sync data-push
lane b3_eval.log LANE=eval 'LEGS=r2main r2no90' RUN_AB=0 FAKE_SOUP_SLEEP=30
waitfor 300 $FB/audit/b3_eval.log "s30 soup r2no90" || exit 1
/bin/sleep 1
newinst
lane b4_eval.log LANE=eval 'LEGS=r2main r2no90' RUN_AB=0
waitfor 300 $FB/audit/b4_eval.log "チェーン完了" || { tail -20 $FB/audit/b4_eval.log; exit 1; }
grep -E "s30|対応評価|評価は済み|port|★" $FB/audit/b4_eval.log | head -20
