#!/bin/bash
# ★ 11/20 Pod: T1 の「作り直した手本」レグ(r3t1rt)。ユーザーの指示。setup.sh(11/03 のキット)の後に打つ。
#   印は $P/stamps_rt に付け、もう一度打てば済んだ段を飛ばす。記録 records/2026-10-30/r3x.md の 11/20 夜。
#   前提(Mac から置く): $P/rt_t1/{src/*.npz,replay.json,tasks.txt,orig.json}(rt_smooth.py export の束)・$P/r3t1m_memE.txt(400 行)・~/r3x/pod1120/(この dir)
#   1) 材料: r3t1ms 14k の zip(73f0344e)→ /work/r3t1ms_c14000/policy → HF の expert_14000(r3t1ms4p)を当てて 今の候補 $CAND(全テンソルの digest を照合)・dgte_t1sm4(2,127)
#   2) 束を EGL で開ループ再生して画像を撮り直す → 再生の out を HF へ退避 → 3) 差し替えた選び出し dgte_t1rt(rt_assemble.py。外れた本は元のまま)
#      → 配合(11/03 と同じ引数・倍率 K=3)→ 元の配合(kit/ref)と照合(名前を dgte_t1sm4 に戻して全 JSON と本数の行が一致)
#   4) 20 step のベンチ(POD_BENCH_ONLY=1 ならここで終わる)→ 5) 学習 14k(ckpt 7k)今の候補から・lr 1.25e-5・expert 面・batch 8
#      学習の間に: 今の候補の memG → 7k が出たら 7k の memG
#   6) expert(7k・14k)を HF へ → 7) 14k の memG → 対の比べ(pair_compare.py)+ 項(rt_terms.py)→ 結果を HF へ
#   止める: 全部の成果が HF にあると確かめたときだけ(POD_AUTOSTOP=1。既定 1)。途中で落ちたら exit 1 で止めない(11/04 の失敗の型)。見張り(rt_watchdog.sh)は 締め切り + 1h(締め切りの既定 = 起動 + 12h。$ST/deadline を書き換えれば延びる・$P/NO_STOP があれば止めない)。
#   memG のサーバ本数は VRAM から決める(学習と並走 = (VRAM − 23GB) / 10.5GB で 1〜3 本、学習の後 = VRAM / 10.5GB で 2〜5 本・CPU の半分まで。POD_NS_TRAIN・POD_NS_FREE で上書き)。
#   採否(学習の前に決めておく): 対で成功が落ちない(得 − 失 ≥ 0・失の側が有意でない)かつ 両方成功の課題で step・経路・回転・手先 jerk が良くなる(jerk の悪化は 5% まで)。落ちたら出さない。
#   usage: setsid nohup bash ~/r3x/pod1120/run_t1rt.sh >> ~/data/parc/pod_rt.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; ST=$P/stamps_rt; TC=$K/work/evalcfg/tc.json; H=$(cd "$(dirname "$0")" && pwd)
TAG=r3t1rt; CTAG=r3t1ms4c14000; CAND=/work/r3t1ms4_c14000/policy; B=$P/rt_t1; TF=$P/r3t1m_memE.txt; RES=$P/results
SRC0=$P/r3gen/dgte_t1sm4; SRC1=$P/r3gen/dgte_t1rt; OUTR=$P/r3gen/rt_t1_out; MIX=/work/mix_r3_$TAG; RUN=/work/pi/runs/pi_$TAG; HFR=katsukiono/parc2026-box; HFD=runs/pod1120
mkdir -p $ST /work/dl /work/pi $P/r3gen $RES
T0=$(cat $ST/t0 2>/dev/null || { date +%s | tee $ST/t0; })
[ -s $ST/deadline ] || echo ${POD_DEADLINE:-$((T0 + 43200))} > $ST/deadline
DEADLINE=$(cat $ST/deadline)
say() { echo "$(date -u '+%m/%d %H:%M:%S') pod_rt[$(( ($(date +%s) - T0) / 60 ))分]: $*"; }
pod_stop() {
  local id; id=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p'); id=${id:-${RUNPOD_POD_ID:-}}
  say "Pod を止める($1、id ${id:-不明})"
  [ -n "$id" ] && command -v runpodctl > /dev/null && { export RUNPOD_API_KEY=${RUNPOD_API_KEY:-$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p')}; runpodctl stop pod "$id"; }
}
if ! kill -0 "$(cat $ST/watchdog_pid 2>/dev/null)" 2>/dev/null; then
  setsid bash $H/rt_watchdog.sh $ST/deadline $P/NO_STOP $P/pod_watchdog.log > /dev/null 2>&1 < /dev/null &
  echo $! > $ST/watchdog_pid
fi
# CPU の数: POD_CPUS → cgroup v2 → cgroup v1(11/20 の A40 のホストは v1 で、nproc はホストの 96 を返す)→ nproc
CPUS=${POD_CPUS:-0}
[ "$CPUS" -gt 0 ] || CPUS=$(awk '{ if ($1 == "max") print 0; else printf "%d", $1 / $2 }' /sys/fs/cgroup/cpu.max 2>/dev/null)
[ "${CPUS:-0}" -gt 0 ] || { cq=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null); cp_=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null); [ "${cq:-0}" -gt 0 ] && [ "${cp_:-0}" -gt 0 ] && CPUS=$(( cq / cp_ )); }
[ "${CPUS:-0}" -gt 0 ] || CPUS=$(nproc)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export HF_HUB_ENABLE_HF_TRANSFER=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONUNBUFFERED=1
hfget() {  # hfget <repo> <token 名> <パス> → 落とした場所を表示
  HF_TOKEN=$(cat $P/.hf_token_$2) $PY -c "import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], repo_type='dataset', local_dir='/work/dl'))" "$1" "$3"
}
hfput() {  # hfput <ファイルか dir> <repo 内のパス>: 上げて、あることを確かめる(main の箱。だめなら models の箱)
  local spec repo tok
  for spec in "$HFR:main" "HF_MODELS_USER/parc2026-models:models"; do
    repo=${spec%%:*}; tok=${spec##*:}
    HF_TOKEN=$(cat $P/.hf_token_$tok) $PY - "$1" "$2" "$repo" <<'PYU' && return 0
import os, sys
from huggingface_hub import HfApi
src, dst, repo = sys.argv[1:4]; api = HfApi()
if os.path.isdir(src):
    api.upload_folder(folder_path=src, path_in_repo=dst, repo_id=repo, repo_type="dataset", commit_message=f"pod1120 {dst}")
    want = {f"{dst}/{os.path.relpath(os.path.join(r, f), src)}" for r, _, fs in os.walk(src) for f in fs}
else:
    api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=repo, repo_type="dataset", commit_message=f"pod1120 {dst}")
    want = {dst}
have = set(api.list_repo_files(repo, repo_type="dataset"))
miss = sorted(want - have)
print(f"  HF {repo}:{dst} {len(want)} 個" + (f" ★ 無い {miss[:3]}" if miss else " OK"))
sys.exit(1 if miss else 0)
PYU
    say "★ $repo へ上げられない($2)"
  done
  return 1
}
sha8() { sha256sum "$1" | cut -c1-8; }
policy_from_zip() {  # policy_from_zip <zip> <出力 dir>(model_weights/policy の中身を <出力>/ へ)
  $PY - "$1" "$2" <<'PYZ'
import sys, zipfile, os, shutil
z = zipfile.ZipFile(sys.argv[1]); dst = sys.argv[2]
mp = [n for n in z.namelist() if n.endswith("model_weights/policy/model.safetensors")]
assert len(mp) == 1, mp
pre = mp[0][: -len("model.safetensors")]
tmp = dst + ".tmp"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for n in z.namelist():
    if n.startswith(pre) and not n.endswith("/"):
        o = os.path.join(tmp, n[len(pre):]); os.makedirs(os.path.dirname(o), exist_ok=True)
        with z.open(n) as s, open(o, "wb") as d:
            shutil.copyfileobj(s, d, 1 << 24)
shutil.rmtree(dst, ignore_errors=True); os.rename(tmp, dst); print("  policy", sorted(os.listdir(dst)))
PYZ
}
memg() { bash $K/oft_gpu/pod1103/pod_memg.sh "$@" >> $P/pod_memg.log 2>&1; }   # memg <名前> <policy dir> <課題一覧> <サーバ本数> <ポート>
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9); VRAM=${VRAM:-80000}
NSA=$(( (VRAM - 23000) / 10500 )); [ $NSA -gt 3 ] && NSA=3; [ $NSA -lt 1 ] && NSA=1; NSA=${POD_NS_TRAIN:-$NSA}          # 学習と並走する memG のサーバ本数
NSB=$(( VRAM / 10500 )); [ $NSB -gt 5 ] && NSB=5; [ $NSB -gt $(( CPUS / 2 )) ] && NSB=$(( CPUS / 2 )); [ $NSB -lt 2 ] && NSB=2; NSB=${POD_NS_FREE:-$NSB}   # 学習の後
say "CPU $CPUS(cgroup)・VRAM ${VRAM}MiB → memG のサーバ 学習中 $NSA 本・学習後 $NSB 本・締め切り $(date -u -d @$DEADLINE '+%m/%d %H:%M') UTC"

# ---- 1) 材料 ----
if [ ! -f $ST/data ]; then
  say "1) 材料"
  [ -s $B/replay.json ] && [ -s $B/orig.json ] && [ -s $B/tasks.txt ] || { say "★ 束が無い $B"; exit 1; }
  [ "$(grep -c . $TF)" = 400 ] || { say "★ 物差し $TF が 400 行でない"; exit 1; }
  if [ ! -f /work/r3t1ms_c14000/policy/model.safetensors ]; then
    z=$(hfget HF_MODELS_USER/parc2026-models models pi/r3/r3t1ms/sub_t1_r3t1msc14000_G.zip) || { say "★ r3t1ms の zip を取れない"; exit 1; }
    [ "$(sha8 "$z")" = 73f0344e ] || { say "★ zip の sha256 が 73f0344e でない"; exit 1; }
    policy_from_zip "$z" /work/r3t1ms_c14000/policy || { say "★ zip の展開"; exit 1; }
    rm -f "$z"
  fi
  if [ ! -f $CAND/model.safetensors ]; then
    HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('HF_MODELS_USER/parc2026-models', repo_type='dataset', allow_patterns='pi/r3/r3t1ms4p/expert_14000/*', local_dir='/work/dl')" > /dev/null || { say "★ expert_14000 を取れない"; exit 1; }
    $PY $K/oft_gpu/rebuild_from_expert.py --base /work/r3t1ms_c14000/policy --expert /work/dl/pi/r3/r3t1ms4p/expert_14000 --out $CAND 2>&1 | tail -3
    [ -f $CAND/model.safetensors ] || { say "★ 今の候補を組み立てられない"; exit 1; }
  fi
  if [ "$(ls $SRC0 2>/dev/null | grep -c 'npz$')" != 2127 ]; then
    t=$(hfget HF_MODELS_USER/parc2026-models models data/r3t1ms4/dgte_t1sm4.tar) || { say "★ dgte_t1sm4.tar を取れない"; exit 1; }
    tar -xf "$t" -C $P/r3gen && rm -f "$t"
    [ "$(ls $SRC0 | grep -c 'npz$')" = 2127 ] || { say "★ dgte_t1sm4 が 2127 本でない"; exit 1; }
  fi
  : > /work/holdout_none.txt
  say "   今の候補 $(sha8 $CAND/model.safetensors)(期待 d9e60177)・dgte_t1sm4 $(ls $SRC0 | wc -l)・束 $(grep -c . $B/tasks.txt) 本"
  [ "$(sha8 $CAND/model.safetensors)" = d9e60177 ] || say "(sha256 は保存のし方で変わりうる。全テンソルの digest は rebuild_from_expert.py が照合済み)"
  touch $ST/data
fi

# ---- 2) EGL で撮り直し ----
if [ ! -f $ST/render ]; then
  NS=$(( CPUS - 1 )); [ $NS -lt 4 ] && NS=4; [ $NS -gt 14 ] && NS=14
  W=/work/rt_t1_w; rm -rf $W; mkdir -p $W $OUTR
  n=$(grep -c . $B/tasks.txt); say "2) EGL で開ループ再生($n 本・$NS 並走)"
  $PY -c "
import json
d = json.load(open('$B/replay.json'))
json.dump({k: ['$B/' + v[0], v[1]] for k, v in d.items()}, open('$W/replay_abs.json', 'w'))" || { say "★ replay.json"; exit 1; }
  awk -v n=$NS -v d=$W/shard_ '{ print > (d (NR-1) % n ".txt") }' $B/tasks.txt
  t0=$(date +%s); RP=()
  for i in $(seq 0 $((NS - 1))); do
    [ -s $W/shard_$i.txt ] || continue
    env ROOT=/work MPLBACKEND=Agg PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        PARC_REPLAY=$W/replay_abs.json PARC_EVAL=1 PARC_REC_JOINT=1 PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 PARC_TASKS_ORDER=file PARC_TC=$TC \
        PARC_TASKS=$W/shard_$i.txt PARC_OUT=$OUTR PARC_MODEL_ID=transplant_t1rt PARC_ROUND=40 PARC_T1_TASKS_CSV=$W/t1csv_$i.csv \
        nice -n 5 $PY $K/work/collect_dpo.py 1 $(grep -c . $W/shard_$i.txt) > $W/log_$i.txt 2>&1 &
    RP+=($!)
  done
  for p in ${RP[@]}; do wait $p; done
  got=$(ls $OUTR | grep -c 'npz$'); say "   再生 $got / $n 本($(( ($(date +%s) - t0) / 60 )) 分)"
  [ "$got" -ge $(( n * 9 / 10 )) ] || { say "★ 再生の出力が 9 割に届かない → 止まる(Pod は止めない)"; grep -ah "Traceback\|Error" $W/log_*.txt | sort | uniq -c | sort -rn | head -5; exit 1; }
  touch $ST/render
fi
if [ ! -f $ST/hf_out ]; then   # 手本は先に退避(データは作り直しが高い)
  ( cd $P/r3gen && tar -cf /work/rt_t1_out.tar rt_t1_out ) && hfput /work/rt_t1_out.tar $HFD/rt_t1_out.tar && touch $ST/hf_out && rm -f /work/rt_t1_out.tar || say "★ 再生の out を HF へ上げられない(続ける)"
fi

# ---- 3) 差し替え → 配合 → 照合 ----
if [ ! -f $ST/mix ]; then
  say "3) 差し替えた選び出し → 配合"
  rm -rf $SRC1 $MIX
  $PY $H/rt_assemble.py $SRC0 $OUTR $B/orig.json $SRC1 --report $P/rt_assemble_t1.json 2>&1 | tee $P/rt_assemble_t1.log | tail -4
  grep -q RT_ASSEMBLE_DONE $P/rt_assemble_t1.log || { say "★ 差し替えが落ちた"; exit 1; }
  $PY $K/oft_gpu/make_mix.py --leg bal --cap 3000 --max-dup 1 --task-cap 0 --cats "Background Textures,Light Conditions" \
    --jerk-drop 0 --l90-share 0 --ruler-init-min 0 --sources $SRC1 --jerk-cache /work/pi/jerk_cache_t1rt.json --tc $TC \
    --out $MIX --meta-out /work/pi/mix_meta_$TAG.json > $P/r3_mix_$TAG.log 2>&1 || { say "★ make_mix"; tail -5 $P/r3_mix_$TAG.log; exit 1; }
  $PY $K/oft_gpu/boost_select.py $MIX 3 >> $P/r3_mix_$TAG.log 2>&1 || { say "★ boost_select"; tail -5 $P/r3_mix_$TAG.log; exit 1; }
  # 元の配合(kit/ref = r3t1ms4)と照合: 名前の dgte_t1rt を dgte_t1sm4 に戻すと、全部の JSON(BOOST・GROUPS・各群の SELECT = 倍率)と MIX.md の本数の行(jerk の節より前)が一致すること
  if $PY $H/rt_mixcheck.py $MIX $K/ref
  then touch $ST/mix; say "   配合は元(r3t1ms4)と同じ顔ぶれ・同じ倍率(差は差し替えた本の中身だけ)"; grep -a "BOOST\|倍\|boost" $P/r3_mix_$TAG.log | tail -2
  else say "★ 配合が元と違う → 学習しない(Pod は止めない)"; exit 1; fi
fi

# ---- 4) ベンチ ----
train() {
  ( cd $K && HF_HUB_CACHE=$K/finals_pi/model_weights/hf_cache/hub HF_HUB_OFFLINE=1 PARC_REC_JOINT=1 PARC_SAVE_NOW_FLAG=/work/.save_now_$TAG \
      $PY work/train_sft_pi05_fast.py --policy $CAND --data $MIX --labels $K/work/pool_labels.csv --holdout 0 \
      --holdout-file /work/holdout_none.txt --device cuda --suffix-dtype fp32 --lr 1.25e-5 --surface expert --k-noise 1 --batch 8 "$@" )
}
if [ ! -f $ST/bench ]; then
  say "4) 20 step のベンチ"
  train --bench 20 --out /work/pi/bench_$TAG > $P/bench_$TAG.log 2>&1
  if grep -q "ベンチ完了" $P/bench_$TAG.log; then grep -aE "ベンチ完了|秒/step|本/秒|学習対象|エピソード" $P/bench_$TAG.log | tail -4; touch $ST/bench
  else say "★ ベンチが通らない → 学習しない(Pod は止めない)"; grep -aE "Error|Traceback|memory" $P/bench_$TAG.log | tail -3; exit 1; fi
  rm -rf /work/pi/bench_$TAG
fi
[ "${POD_BENCH_ONLY:-0}" = 1 ] && { say "POD_BENCH_ONLY → ここまで(POD_RT_BENCH_DONE)"; exit 0; }

# ---- 5) 学習(並走: 今の候補の memG → 7k の memG)----
STEPS=${POD_STEPS:-14000}; HALF=$(( STEPS / 2 ))
(
  [ -f $RUN/checkpoint/model.safetensors ] || sleep 240   # 学習が GPU に載ってから
  memg ${CTAG}_t1 $CAND $TF $NSA 8590
  until grep -aq "checkpoint .*ckpt_$HALF" $P/r3_train_$TAG.log 2>/dev/null || [ -f $ST/train_end ]; do sleep 60; done
  if [ -f $RUN/ckpt_$HALF/model.safetensors ]; then
    # コンテナのディスクは止まると消える → 途中の ckpt の expert は出た時点で HF へ退避する(段 6 は印を見て飛ばす)
    [ -f $ST/hfx_$HALF ] || { rm -rf /work/exp_$TAG/expert_$HALF
      $PY $K/oft_gpu/export_expert.py $RUN/ckpt_$HALF /work/exp_$TAG/expert_$HALF > $P/export_$HALF.log 2>&1 && hfput /work/exp_$TAG/expert_$HALF $HFD/${TAG}p/expert_$HALF \
        && touch $ST/hfx_$HALF && say "   expert_$HALF → HF $HFD/${TAG}p/(学習の途中で退避)" || say "★ expert_$HALF の途中の退避に失敗(段 6 でもう一度)"; }
    memg ${TAG}c${HALF}_t1 $RUN/ckpt_$HALF $TF $NSA 8600
  fi
) &
MG=$!
if [ ! -f $RUN/checkpoint/model.safetensors ]; then
  [ "$(date +%s)" -lt $((DEADLINE - 3 * 3600)) ] || say "(締め切りまで 3 時間を切っている。学習は始める)"
  say "5) 学習 $STEPS step(ckpt $HALF)"
  train --steps $STEPS --ckpt-steps $HALF --resume-dir $P/resume_r3/$TAG --save-full --out $RUN >> $P/r3_train_$TAG.log 2>&1
  rc=$?
  [ -f $RUN/checkpoint/model.safetensors ] || { touch $ST/train_end; say "★ 学習が落ちた(rc=$rc)→ Pod は止めない"; tail -3 $P/r3_train_$TAG.log; exit 1; }
  say "   学習おわり: $(grep -a '^\[sft\]' $P/r3_train_$TAG.log | tail -1 | cut -c1-120)"
fi
touch $ST/train_end

# ---- 6) expert を HF へ ----
for d in $RUN/checkpoint $RUN/ckpt_$HALF; do
  n=$(basename $d); [ "$n" = checkpoint ] && n=$STEPS || n=$HALF
  [ -f $ST/hfx_$n ] && continue
  [ -f $d/model.safetensors ] || { say "★ $d が無い"; continue; }
  rm -rf /work/exp_$TAG/expert_$n
  $PY $K/oft_gpu/export_expert.py $d /work/exp_$TAG/expert_$n > $P/export_$n.log 2>&1 && hfput /work/exp_$TAG/expert_$n $HFD/${TAG}p/expert_$n && touch $ST/hfx_$n && say "   expert_$n → HF $HFD/${TAG}p/" || say "★ expert_$n を HF へ上げられない"
done

# ---- 7) 14k の memG → 比べ ----
say "7) $STEPS の memG"
memg ${TAG}c${STEPS}_t1 $RUN/checkpoint $TF $NSB 8610
wait $MG 2>/dev/null
[ -f $RES/memg_${TAG}c${HALF}_t1/DONE ] || { [ -f $RUN/ckpt_$HALF/model.safetensors ] && memg ${TAG}c${HALF}_t1 $RUN/ckpt_$HALF $TF $NSB 8620; }
[ -f $RES/memg_${CTAG}_t1/DONE ] || memg ${CTAG}_t1 $CAND $TF $NSB 8630
for nm in ${TAG}c${STEPS}_t1 ${CTAG}_t1; do [ -f $RES/memg_$nm/DONE ] || { say "★ memG $nm が無い → Pod は止めない"; tail -3 $P/pod_memg.log; exit 1; }; done
if [ ! -d $RES/memg_r3t1ms4c14000_t1_1104 ]; then   # 参考: 11/04 の Pod で測った同じモデルの memG(機械の違いだけの揺れを見る)
  t=$(hfget HF_MODELS_USER/parc2026-models models data/pod1103/pod_memg_t1.tar 2>/dev/null) && mkdir -p /work/old1104 && tar -xf "$t" -C /work/old1104 && [ -d /work/old1104/memg_r3t1ms4c14000_t1 ] && mv /work/old1104/memg_r3t1ms4c14000_t1 $RES/memg_r3t1ms4c14000_t1_1104
fi
{
  for n in $STEPS $HALF; do
    [ -f $RES/memg_${TAG}c${n}_t1/DONE ] || continue
    echo "== Pod T1 memG: $TAG $n vs 今の候補($CTAG)"; $PY $K/oft_gpu/pair_compare.py $RES/memg_${TAG}c${n}_t1 $RES/memg_${CTAG}_t1 $TF --names ${TAG}_$n,cand 2>&1 | tail -8
    $PY $H/rt_terms.py $RES/memg_${TAG}c${n}_t1 $RES/memg_${CTAG}_t1 --names ${TAG}_$n,cand 2>&1
  done
  if [ -d $RES/memg_r3t1ms4c14000_t1_1104 ]; then
    echo "== 参考(機械の違いだけ): 今の候補 この Pod vs 11/04 の Pod"; $PY $K/oft_gpu/pair_compare.py $RES/memg_${CTAG}_t1 $RES/memg_r3t1ms4c14000_t1_1104 $TF --names now,1104 2>&1 | tail -8
    $PY $H/rt_terms.py $RES/memg_${CTAG}_t1 $RES/memg_r3t1ms4c14000_t1_1104 --names now,1104 2>&1
  fi
} 2>&1 | tee $P/pod_compare_rt.txt
ok=1
( cd $RES && tar -cf /work/pod_memg_rt_t1.tar memg_${TAG}c${STEPS}_t1 memg_${CTAG}_t1 $([ -d memg_${TAG}c${HALF}_t1 ] && echo memg_${TAG}c${HALF}_t1) ) && hfput /work/pod_memg_rt_t1.tar $HFD/pod_memg_rt_t1.tar || ok=0
hfput $P/pod_compare_rt.txt $HFD/pod_compare_rt_t1.txt || ok=0
mkdir -p /work/rt_logs && cp $P/pod_rt.log $P/pod_memg.log $P/r3_train_$TAG.log $P/r3_mix_$TAG.log $P/bench_$TAG.log $P/rt_assemble_t1.log $P/rt_assemble_t1.json $MIX/MIX.md /work/rt_logs/ 2>/dev/null
hfput /work/rt_logs $HFD/logs_t1 || ok=0
[ -f $ST/hfx_$STEPS ] && [ -f $ST/hf_out ] || ok=0
if [ $ok = 1 ]; then
  say "POD_RT_DONE(成果は全部 HF $HFR:$HFD にある)"
  [ "${POD_AUTOSTOP:-1}" = 1 ] && [ ! -f $P/NO_STOP ] && pod_stop "T1 のレグが終わって成果を確かめた"
else
  say "★ POD_RT_INCOMPLETE: HF に上がっていない成果がある → Pod は止めない"
fi
