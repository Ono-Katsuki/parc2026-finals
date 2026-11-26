source "$(dirname "$0")/lib.sh"
reset
# c1: r2main の学習が済み、印を付けた直後の persist(data-push)の途中で死ぬ
export FAKE_PUSH_SLEEP=3
lane c1_train.log LANE=train 'LEGS=r2main r2no90'
t=0; while [ ! -f $FB/home/data/parc/stamps/s20_r2main_0 ]; do /bin/sleep 0.1; t=$((t+1)); [ $t -gt 3000 ] && { echo timeout; exit 1; }; done
/bin/sleep 1   # persist の push が始まって確定する前
tail -2 $FB/push.log
newinst
echo "--- S3: s20 印 $(ls $FB/s3/parc/stamps | grep -c s20_r2main) / adapters: $(ls $FB/s3/parc/adapters 2>/dev/null | tr '\n' ' ') / resume: $(ls $FB/s3/parc/resume 2>/dev/null) step $(cat $FB/s3/parc/resume/r2main_s0/trainer_state.json 2>/dev/null | grep -o '"step": [0-9]*')"
export FAKE_PUSH_SLEEP=0
lane c2_train.log LANE=train 'LEGS=r2main r2no90'
waitfor 300 $FB/audit/c2_train.log "学習レーン完了" || { tail -30 $FB/audit/c2_train.log; exit 1; }
grep -E "再開点|--resume|HF 退避: adapters|s21" $FB/audit/c2_train.log
