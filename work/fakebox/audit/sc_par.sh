source "$(dirname "$0")/lib.sh"
reset
# 09/30 評価の並列: 学習が無い間は EVAL_PAR_IDLE(4)本、学習レーンが印を置いたら EVAL_PAR(2)本に減らし、止めた分は見直しで測る
export FAKE_NMUL=18000
lane par_train1.log LANE=train "LEGS=r2main"
waitfor 600 $FB/audit/par_train1.log "学習レーン完了" || { tail -20 $FB/audit/par_train1.log; exit 1; }
echo "学習レーン 1 の後の印: $(ls $FB/work/.train_pending 2>/dev/null || echo 無し)"
lane par_eval.log LANE=eval "LEGS=r2main r2no90" RUN_AB=0 CKPT_EVAL_LEGS=none FAKE_COLLECT_SLEEP=0.4
waitfor 600 $FB/audit/par_eval.log "本に分けて測る" || { tail -20 $FB/audit/par_eval.log; exit 1; }
grep "本に分けて測る" $FB/audit/par_eval.log | head -1
/bin/sleep 3
lane par_train2.log LANE=train "LEGS=r2no90"     # 学習を始める → 印 → 評価が 2 本に減らす
waitfor 120 $FB/audit/par_eval.log "並列を" || { echo "減らさなかった"; tail -20 $FB/audit/par_eval.log; }
grep -E "並列を|見直し" $FB/audit/par_eval.log | head -4
waitfor 900 $FB/audit/par_eval.log "チェーン完了" || { tail -30 $FB/audit/par_eval.log; exit 1; }
first=$(grep -o "s60 T1/T2 対応評価: [a-z0-9_]*" $FB/audit/par_eval.log | head -1 | sed 's/.*: //')
nt=$(grep -c . $(grep -o "($first の物差し[^)]*" /dev/null) 2>/dev/null)
echo "$first の結果: $(ls $FB/home/data/parc/results/eval_$first | grep -c npz) タスク(DONE $( [ -f $FB/home/data/parc/results/eval_$first/DONE ] && echo あり || echo なし))"
grep -E "★ s60|エピソード .* / 期待" $FB/audit/par_eval.log | head -5
grep -o "本に分けて測る" $FB/audit/par_eval.log | wc -l | tr -d ' ' | sed 's/^/分けて測った物差し: /'
grep "本に分けて測る" $FB/audit/par_eval.log | sed 's/(GPU.*//' | sort | uniq -c | head -8
echo "学習レーン 2: $(tail -1 $FB/audit/par_train2.log)"
