source "$(dirname "$0")/lib.sh"
reset
# 前の走行: r2main を 20000 step まで(再開点 18432 を S3 へ)
lane p1_train.log LANE=train 'LEGS=r2main r2no90' FAKE_HANG_AT=20000
waitfor 120 $FB/audit/p1_train.log "FAKE_HANG_AT" || exit 1
/bin/sleep 3
newinst
echo "--- S3 (前): resume=$(ls $FB/s3/parc/resume | tr '\n' ' ') stamps=$(ls $FB/s3/parc/stamps | wc -l | tr -d ' ')"
# 新しいインスタンスの data-pull が途中で失敗(プールと一部だけ戻り、resume/stamps/adapters は戻らない)して exit 1
cat > $FB/bin/parc-home-sync <<'PH'
#!/bin/bash
FB=/tmp/fakebox; S3=$FB/s3; D=$HOME/data
echo "$(date '+%H:%M:%S') parc-home-sync $* start pid=$$" >> $FB/push.log
case "$1" in
  data-push) stg=$FB/s3_staging_$$; rm -rf "$stg"; mkdir -p "$stg" "$S3"; rsync -a --delete "$D/" "$stg/"; rsync -a --delete "$stg/" "$S3/"; rm -rf "$stg";;
  data-pull) mkdir -p "$D"; rsync -a --exclude 'parc/resume' --exclude 'parc/adapters' "$S3/" "$D/"; echo "data-pull: 接続が切れた" >&2; exit 1;;
esac
PH
chmod +x $FB/bin/parc-home-sync
lane p2_train.log LANE=train 'LEGS=r2main r2no90'
/bin/sleep 6
grep -E "data-pull|再開点|step 0|s15|ベンチ|★" $FB/audit/p2_train.log | head -8
echo "--- marker: $(ls -a $FB/work | grep parc_pulled)"
echo "--- S3 (後): resume=$(ls $FB/s3/parc/resume 2>/dev/null | tr '\n' ' ') step=$(grep -o '"step": [0-9]*' $FB/s3/parc/resume/r2main_s0/trainer_state.json 2>/dev/null) stamps=$(ls $FB/s3/parc/stamps | tr '\n' ' ')"
killall_fake; cp $AUD/overlay/bin/parc-home-sync $FB/bin/
