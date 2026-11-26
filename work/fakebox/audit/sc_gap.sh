source "$(dirname "$0")/lib.sh"
reset
lane g0_train.log LANE=train 'LEGS=r2main'
waitfor 300 $FB/audit/g0_train.log "学習レーン完了" || exit 1
# 評価レーンの標準出力(= chain_eval.log、tail -f で見える行)に時刻を付ける。物差し 1 タスク 0.1 秒
( cd $FB/work && exec $VPY -c 'import os,sys; os.setsid(); os.execvp("env", ["env"]+sys.argv[1:])' LANE=eval LEGS=r2main RUN_AB=0 FAKE_COLLECT_SLEEP=0.1 bash -c "bash $FB/work/kit/oft_gpu/box_chain.sh 2>&1 | perl -MTime::HiRes=time -ne 'BEGIN{\$|=1} printf \"%.1f %s\", time, \$_' > $FB/audit/g1_eval_ts.log" ) &
echo $! >> $FB/audit/pgids
waitfor 300 $FB/audit/g1_eval_ts.log "チェーン完了" || exit 1
perl -ne '($t,$l)=split / /,$_,2; if(defined $p){$g=$t-$p; printf "%5.1fs 無音の後: %s", $g, $l if $g>2} $p=$t' $FB/audit/g1_eval_ts.log
