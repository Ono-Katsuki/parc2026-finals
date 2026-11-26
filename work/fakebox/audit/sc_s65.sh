source "$(dirname "$0")/lib.sh"
reset
lane s1_train.log LANE=train 'LEGS=r2main' FAKE_HANG_AT=30000
waitfor 120 $FB/audit/s1_train.log "FAKE_HANG_AT" || exit 1
# 評価レーン: s65(r2main の ckpt_18000 を l90b)の焼きの途中で評価レーンだけ殺す(インスタンスは生きている)
lane s1_eval.log LANE=eval 'LEGS=r2main' RUN_AB=0 FAKE_SOUP_SLEEP=20
waitfor 120 $FB/audit/s1_eval.log "s65 途中 ckpt 評価" || exit 1
/bin/sleep 2
pg=$(tail -1 $FB/audit/pgids); kill -9 -- -$pg; sed -i '' '$d' $FB/audit/pgids
echo "--- 評価レーンを同じインスタンスで起こし直す"
lane s2_eval.log LANE=eval 'LEGS=r2main' RUN_AB=0 EVAL_WAIT_H=1
waitfor 300 $FB/audit/s2_eval.log "チェーン完了\|来ない" || { tail -5 $FB/audit/s2_eval.log; }
grep -E "s65|c18000|来ない" $FB/audit/s2_eval.log | head; ls $FB/home/data/parc/stamps | grep c18000 || echo "(r2main_c18000_l90b の印なし = 測られていない)"
ls -a $FB/work | grep ckpt_tried
