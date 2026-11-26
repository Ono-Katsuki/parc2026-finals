#!/bin/zsh
# ★ 11/20 Pod に置いた試走の束(段 A だけ)を、最終の束(A・D・E・F・B・C)へ差し替えて T1 のレグ本番を起動する。
#   確かめること(どれか外れたら何もしないで止まる):
#     ・前の束と後の束で、同じ task_id の行動列が変わっていない(rt_bundle_diff.py。変わっていたら Pod の出力を消す必要がある → 手で)
#     ・Pod で試走(run_t1rt.sh)が終わっていて、ベンチまで通っている(POD_RT_BENCH_DONE・印 bench)
#   やること: 束を Pod へ($P/rt_t1 は rt_t1_prev へ退ける)→ 印 render・hf_out・mix を消す(data・bench は残す)→ 本番を起動 → 本数を表示
#   collect_dpo.py は出力のある task_id を飛ばすので、足された本だけ再生される。
#   usage: rt_pod_swap.sh <前の束 dir> <後の束 dir> <ssh の port> <user@host>   印 RT_POD_SWAP_DONE
set -e
cd ~/dev/PARC2026_pre
A=$1; U=$2; PORT=$3; HOST=$4
SC=/tmp/scratchpad
O=$(cat $SC/sshopt); P=/root/data/parc
[ -s $U/replay.json ] && [ -s $U/orig.json ] && [ -s $U/tasks.txt ] || { echo "★ 後の束が無い $U"; exit 1; }
./venv/bin/python work/t2eval/pte/rt_bundle_diff.py $A $U $SC/rt_changed.txt | tee $SC/rt_bundle_diff.txt
grep -q RT_BUNDLE_DIFF_DONE $SC/rt_bundle_diff.txt || { echo "★ 束の比べが落ちた"; exit 1; }
[ -s $SC/rt_changed.txt ] && { echo "★ 行動列が変わった task_id がある($SC/rt_changed.txt)→ Pod の出力を消してから手で"; exit 1; }
# 前の束にあって後の束に無い本は、Pod に出力が残っても rt_assemble.py が後の束の orig.json にある task_id だけを読むので、元の手本のままになる(止めない。本数は上の行に出る)。
ssh ${=O} -p $PORT $HOST "grep -aq 'POD_RT_BENCH_DONE' $P/pod_rt.log && [ -f $P/stamps_rt/bench ] && [ -f $P/stamps_rt/mix ]" || { echo "★ Pod の試走がベンチまで通っていない"; exit 1; }
n=$(ssh ${=O} -p $PORT $HOST "ps -eo args | grep -c '[r]un_t1rt.sh'; true")
[ "$n" = 0 ] || { echo "★ Pod で run_t1rt.sh がまだ動いている($n)"; exit 1; }
ssh ${=O} -p $PORT $HOST "cd $P && [ ! -e rt_t1_prev ] && mv rt_t1 rt_t1_prev && mkdir rt_t1"
COPYFILE_DISABLE=1 tar cf - -C $U . | ssh ${=O} -p $PORT $HOST "cd $P/rt_t1 && tar xf - --no-same-owner"
ssh ${=O} -p $PORT $HOST "cd $P && echo \"束 \$(grep -c . rt_t1/tasks.txt) 本・src \$(ls rt_t1/src | wc -l)・前 \$(grep -c . rt_t1_prev/tasks.txt) 本・再生済み \$(ls r3gen/rt_t1_out | wc -l)\" && mv stamps_rt/render stamps_rt/render.trial && mv stamps_rt/hf_out stamps_rt/hf_out.trial && mv stamps_rt/mix stamps_rt/mix.trial && ls stamps_rt | tr '\n' ' '"
ssh ${=O} -p $PORT $HOST "setsid nohup bash /root/r3x/pod1120/run_t1rt.sh >> $P/pod_rt.log 2>&1 < /dev/null &
sleep 3; echo; ps -eo args | grep -c '[r]un_t1rt.sh'; tail -2 $P/pod_rt.log | awk '{print substr(\$0,1,200)}'"
echo "RT_POD_SWAP_DONE"
