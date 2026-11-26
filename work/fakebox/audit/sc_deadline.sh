source "$(dirname "$0")/lib.sh"
reset
# 09/30 box は起動から 12 時間で必ず止まる。評価の途中結果(~/data/parc/evalpart)を止まる前に push すれば、次の起動で続きから測る
export FAKE_NMUL=18000
L="r2main"
lane dl_train.log LANE=train "LEGS=$L"
lane dl_eval.log LANE=eval "LEGS=$L" RUN_AB=0 FAKE_COLLECT_SLEEP=0.25
waitfor 900 $FB/audit/dl_eval.log "s60 T1/T2 対応評価" || { tail -20 $FB/audit/dl_eval.log; exit 1; }
EP=$FB/home/data/parc/evalpart
t=0; until [ "$(ls $EP/eval_*/ 2>/dev/null | grep -c npz)" -ge 12 ]; do /bin/sleep 0.2; t=$((t+1)); [ $t -ge 600 ] && { echo "evalpart が増えない"; ls -R $EP | head; exit 1; }; done
first=$(ls -d $EP/eval_* | head -1); n_before=$(ls $first | grep -c npz)
echo "止める前: $(basename $first) に $n_before タスク(DONE $( [ -f $first/DONE ] && echo あり || echo なし))"
FAKE_PUSH_SLEEP=0 parc-home-sync data-push   # 見張り(deadline_guard)の push の代わり
killall_fake; newinst
echo "新しいインスタンスの ~/data: evalpart $(ls $EP 2>/dev/null | wc -l | tr -d ' ') 個(pull 前)"
lane dl_train2.log LANE=train "LEGS=$L"
lane dl_eval2.log LANE=eval "LEGS=$L" RUN_AB=0
waitfor 900 $FB/audit/dl_eval2.log "チェーン完了" || { tail -30 $FB/audit/dl_eval2.log; exit 1; }
name=$(basename $first)
nt=$(ls $FB/home/data/parc/results/$name | grep -c npz)
echo "起動し直した後: $name の結果 $nt タスク(DONE $( [ -f $FB/home/data/parc/results/$name/DONE ] && echo あり || echo なし))"
echo "評価レーン 2 回目の $name: $(grep -A3 "対応評価: ${name#eval_}" $FB/audit/dl_eval2.log | grep -o '完了: [0-9]* タスク' | head -1)"
grep -n "★" $FB/audit/dl_eval2.log | head -10
ls $FB/home/data/parc/results | grep -c '^eval_'
