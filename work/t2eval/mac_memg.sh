#!/bin/zsh
# ★ 11/02 夜 T2 の memG(box の ruler_eval.sh memG と同じ組: r3t2m3_memE.txt の 400 課題 × 1 本・init 0・seed 42・PARC_GOLDEN=0)を Mac で測る。
#   ユーザーの指示。box の 316(80k)とは機械が違うので、80k も Mac で測って対で比べる。
#   サーバは finals_pi/policy_server.py の写し(提出版との違いは PARC_GOLDEN の既定だけ → env で 0 を渡す)。env -i で box と同じく余計な env を渡さない。
#   usage: zsh work/t2eval/mac_memg.sh <名前> <policy dir>  (例: r3t2m3c80000 work/t2eval/policy_80k)
#   出力: work/t2eval/res_<名前>/(課題ごとの npz)・DONE。記録 records/2026-10-30/r3x.md。
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
NAME=$1; POL=${2:A}; PORT=${MEMG_PORT:-8475}
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; R=work/t2eval; TF=${MEMG_TASKS:-$R/r3t2m3_memE.txt}   # ★ 11/03 T1 は MEMG_TASKS=work/t2eval/r3t1m_memE.txt
say() { echo "$(date -u '+%m/%d %H:%M:%S') mac_memg[$NAME]: $*"; }
[ -f $POL/model.safetensors ] || { say "★ $POL/model.safetensors が無い"; exit 1; }
[ "$(grep -c . $TF)" = "${MEMG_N:-400}" ] || { say "★ $TF が ${MEMG_N:-400} 行でない"; exit 1; }
OUT=$R/res_$NAME; [ -f $OUT/DONE ] && { say "測り済み"; exit 0; }
mkdir -p $OUT work/t1csv work/logs
S=$R/srv_$NAME; rm -rf $S; mkdir -p $S/model_weights
cp finals_pi/policy_server.py $S/; ln -s $KIT/finals_pi/vendor $S/vendor
ln -s $POL $S/model_weights/policy; ln -s $KIT/finals_pi/model_weights/hf_cache $S/model_weights/hf_cache
( cd $S && exec env -i HOME=$HOME PATH=/usr/bin:/bin:/usr/sbin:/sbin PARC_GOLDEN=0 PARC_TE=${MEMG_TE:-0} PARC_SPD=${MEMG_SPD:-1} PARC_SPDR=${MEMG_SPDR:-} PARC_TE_BUDGET=999999999 $KIT/venv/bin/python policy_server.py --port $PORT ) > $R/srv_$NAME.log 2>&1 &
SP=$!
for n in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback $R/srv_$NAME.log && break; sleep 5; done
curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバ起動失敗"; tail -5 $R/srv_$NAME.log; kill $SP 2>/dev/null; exit 1; }
say "測る: 400 課題 × 1 本(seed 42・init 0・PARC_GOLDEN=0)"; t0=$(date +%s)
env MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
    PARC_REC_JOINT=${MEMG_REC_JOINT:-0} PARC_EVAL=1 PARC_POLICY_URL=http://127.0.0.1:$PORT PARC_POLICY_PROTO=official PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 \
    PARC_TC=work/evalcfg/tc.json PARC_TASKS=$TF PARC_OUT=$OUT PARC_MODEL_PATH=$POL PARC_T1_TASKS_CSV=work/t1csv/t2eval_$NAME.csv \
    ./venv/bin/python work/collect_dpo.py 1 ${MEMG_N:-400} > $R/col_$NAME.log 2>&1
rc=$?; kill $SP 2>/dev/null; wait $SP 2>/dev/null
got=$(ls $OUT/*.npz 2>/dev/null | wc -l | tr -d ' ')
say "結果 $got / 400 課題(rc=$rc、$(( ($(date +%s) - t0) / 60 )) 分)"
if [ "$got" -ge "${MEMG_MIN:-380}" ]; then touch $OUT/DONE; say "MEMG_DONE $OUT"; else say "★ 欠けが多い → DONE を付けない"; fi
