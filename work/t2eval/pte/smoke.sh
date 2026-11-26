#!/bin/zsh
# ★ 11/05 提出サーバ(既定 PARC_TE=10・GOLDEN 0)を env なしで起動 → res_pteT2w10 と行動列がビット一致か。次に PARC_TE_BUDGET=30 で安全弁の切り替えを通す。
cd ~/dev/PARC2026_pre; R=work/t2eval; D=$R/pte; KIT=$PWD; LP=$HOME/dev/LIBERO-plus; PY=$KIT/venv/bin/python
head -1 $D/t2_40.txt > $D/smoke_task.txt
for mode in plain valve; do
  S=$D/srv_$mode; O=$D/res_smoke_$mode; rm -rf $S $O; mkdir -p $S/model_weights $O
  cp $D/srv_sub/policy_server.py $S/; ln -s $KIT/finals_pi/vendor $S/vendor; ln -s $KIT/$D/policy $S/model_weights/policy; ln -s $KIT/finals_pi/model_weights/hf_cache $S/model_weights/hf_cache
  extra=(); [ $mode = valve ] && extra=(PARC_TE_BUDGET=30)
  ( cd $S && exec env -i HOME=$HOME PATH=/usr/bin:/bin:/usr/sbin:/sbin $extra $PY policy_server.py --port 8476 ) > $D/srv_$mode.log 2>&1 &
  SP=$!
  for n in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8476/health && break; sleep 5; done
  env MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1 PARC_EVAL=1 PARC_POLICY_URL=http://127.0.0.1:8476 PARC_POLICY_PROTO=official PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 \
    PARC_TC=work/evalcfg/tc.json PARC_TASKS=$D/smoke_task.txt PARC_OUT=$O PARC_MODEL_PATH=$KIT/$D/policy PARC_T1_TASKS_CSV=work/t1csv/smoke_$mode.csv $PY work/collect_dpo.py 1 1 > $D/col_$mode.log 2>&1
  kill $SP; wait $SP 2>/dev/null; echo "$mode rc 完了 $(ls $O/*.npz | wc -l)"; grep -c Traceback $D/srv_$mode.log; tail -1 $D/col_$mode.log | cut -c1-100
done
$PY - <<'P'
import glob,os,numpy as np
D='work/t2eval/pte/'
f=glob.glob(D+'res_smoke_plain/*.npz')[0]; n=os.path.basename(f); g=lambda p:np.load(p,allow_pickle=True)['action_0']
a,b,c=g(f),g('work/t2eval/res_pteT2w10/'+n),g(D+'res_smoke_valve/'+n)
print(n[:50],'長さ',len(a),len(b),len(c),'ビット一致 plain vs 測定',a.shape==b.shape and (a==b).all())
print('valve vs 測定 最初の差の step',next((i for i in range(min(len(a),len(c))) if (c[i]!=a[i]).any()),None))
P
echo SMOKE_DONE
