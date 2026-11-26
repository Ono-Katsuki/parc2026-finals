source "$(dirname "$0")/lib.sh"
reset
# 最初の大きな push(錠を 25 秒握る)が走っている間に学習レーンを始める
( exec $VPY -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' flock $FB/work/.push.lock /bin/sleep 25 ) & echo $! >> $FB/audit/pgids
/bin/sleep 0.5
T0=$(date +%s)
( cd $FB/work && exec $VPY -c 'import os,sys; os.setsid(); os.execvp("env", ["env"]+sys.argv[1:])' LANE=train LEGS=r2main bash -c "bash $FB/work/kit/oft_gpu/box_chain.sh 2>&1 | perl -MTime::HiRes=time -ne 'BEGIN{\$|=1} printf \"%.1f %s\", time, \$_' > $FB/audit/lock_train_ts.log" ) &
echo $! >> $FB/audit/pgids
waitfor 120 $FB/audit/lock_train_ts.log "学習レーン完了" || exit 1
perl -ne '($t,$l)=split / /,$_,2; if(defined $p){$g=$t-$p; printf "%5.1fs 無音の後: %s", $g, $l if $g>2} $p=$t' $FB/audit/lock_train_ts.log
grep -n "step 36000/36000\|学習完了\|再開点を data-push" $FB/audit/lock_train_ts.log | head -5
