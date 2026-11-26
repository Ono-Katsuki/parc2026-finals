#!/bin/bash
# ★ 11/03 Pod の本体(setup.sh の後)。印は $P/stamps_pod に付け、もう一度打てば済んだ段を飛ばす。記録 records/2026-10-30/r3x.md の 11/03 夜。
#   1) 材料: T2 41k の zip(sha 4e83c9ee)→ /work/t2_41k/policy、T1 r3t1ms 14k の zip(73f0344e)→ /work/r3t1ms_c14000/policy、
#            選び出し dgte_t2sm2(5,713)・dgte_t1sm4(2,127)→ $P/r3gen
#   2) T1 r3t1ms4: 配合を作り直して Mac の表(kit/ref)と照合 → 20 step のベンチ → 14k step(ckpt 7k)。終わったら expert を HF へ
#   3) T2 の練習(dag_t2_roll.sh): 41k を init 0・seed 42・固定ノイズで、手本のある全課題(物差し memE の 400 は除く)へ。失敗は先生 v1 へ(並走)
#   4) 先生の出力 → 通しの手本 → 平滑化(dag_fill_chain.sh、ppds50〜52)
#   5) T2 の学習(~/r3x/pod1103/t2train.sh があれば。練習の間に Mac から置く)
#   POD_DEADLINE(epoch 秒、既定 起動 + 14h): 過ぎたら新しい段を始めない。練習は POD_ROLL_H 時間(既定 7.5)で打ち切る。
#   usage: setsid nohup bash ~/r3x/pod1103/run.sh >> ~/data/parc/pod_run.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; ST=$P/stamps_pod; TC=$K/work/evalcfg/tc.json
mkdir -p $ST /work/dl
T0=$(cat $ST/t0 2>/dev/null || { date +%s | tee $ST/t0; })
DEADLINE=${POD_DEADLINE:-$((T0 + 14 * 3600))}
say() { echo "$(date -u '+%m/%d %H:%M:%S') pod_run[$(( ($(date +%s) - T0) / 60 ))分]: $*"; }
pod_stop() {  # ★ 11/03 止め忘れの防止(ユーザー方針)。stop はディスクを残す。runpodctl と RUNPOD_POD_ID は Pod に入っている
  local id; id=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p'); id=${id:-${RUNPOD_POD_ID:-}}
  say "Pod を止める($1、id ${id:-不明})"
  [ -n "$id" ] && command -v runpodctl > /dev/null && { export RUNPOD_API_KEY=${RUNPOD_API_KEY:-$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p')}; runpodctl stop pod "$id"; }
}
# 見張り: 締め切りの 1 時間後に、何が動いていても止める(この本体が死んでも残るよう別のセッションで)
if [ ! -f $ST/watchdog_on ] || ! kill -0 "$(cat $ST/watchdog_pid 2>/dev/null)" 2>/dev/null; then
  setsid bash -c "sleep \$(( $DEADLINE + 3600 - \$(date +%s) )); echo \"\$(date -u) 締め切り+1h → stop\" >> $P/pod_watchdog.log; id=\$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p'); RUNPOD_API_KEY=\$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p') runpodctl stop pod \$id >> $P/pod_watchdog.log 2>&1" > /dev/null 2>&1 < /dev/null &
  echo $! > $ST/watchdog_pid; touch $ST/watchdog_on
fi
# ★ 11/03 Pod は nproc がホストの 128 を返すが cgroup の上限は 13.6 CPU → CPU 数は cgroup から。スレッドも絞る(torch・numpy が 128 本立てて奪い合う)
CPUS=$(awk '{ if ($1 == "max") print 0; else printf "%d", $1 / $2 }' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${CPUS:-0}" -gt 0 ] || CPUS=$(nproc)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export HF_HUB_ENABLE_HF_TRANSFER=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONUNBUFFERED=1
hfget() {  # hfget <repo> <token 名> <パス> → 落とした場所を表示
  HF_TOKEN=$(cat $P/.hf_token_$2) $PY -c "import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], repo_type='dataset', local_dir='/work/dl'))" "$1" "$3"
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

# ---- 1) 材料 ----
if [ ! -f $ST/data ]; then
  say "1) 材料"
  for spec in "pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip:4e83c9ee:/work/t2_41k/policy" "pi/r3/r3t1ms/sub_t1_r3t1msc14000_G.zip:73f0344e:/work/r3t1ms_c14000/policy"; do
    IFS=: read -r rel sh dst <<< "$spec"
    [ -f $dst/model.safetensors ] && continue
    z=$(hfget HF_MODELS_USER/parc2026-models models "$rel") || { say "★ $rel を取れない"; exit 1; }
    [ "$(sha8 "$z")" = "$sh" ] || { say "★ $rel の sha256 が $sh でない"; exit 1; }
    policy_from_zip "$z" "$dst" || { say "★ $rel の展開"; exit 1; }
    rm -f "$z"
  done
  for spec in "data/r3t2m4/dgte_t2sm2.tar:dgte_t2sm2:5713" "data/r3t1ms4/dgte_t1sm4.tar:dgte_t1sm4:2127"; do
    IFS=: read -r rel nm n <<< "$spec"
    [ "$(ls $P/r3gen/$nm 2>/dev/null | grep -c 'npz$')" = "$n" ] && continue
    t=$(hfget HF_MODELS_USER/parc2026-models models "$rel") || { say "★ $rel を取れない"; exit 1; }
    tar -xf "$t" -C $P/r3gen && rm -f "$t"
    k=$(ls $P/r3gen/$nm | grep -c 'npz$'); [ "$k" = "$n" ] || { say "★ $nm が $k 本(期待 $n)"; exit 1; }
  done
  cp $K/work/t2eval/r3t2m3_memE.txt $P/r3t2m_memE.txt; : > $P/r3holes_T2.txt
  say "   T2 41k・T1 14k・dgte_t2sm2 $(ls $P/r3gen/dgte_t2sm2 | wc -l)・dgte_t1sm4 $(ls $P/r3gen/dgte_t1sm4 | wc -l)・物差し $(wc -l < $P/r3t2m_memE.txt)"
  touch $ST/data
fi

# ---- 2) T1 r3t1ms4: 配合・照合・ベンチ・学習(背景)----
TAG1=r3t1ms4; MIX1=/work/mix_r3_$TAG1; RUN1=/work/pi/runs/pi_$TAG1; mkdir -p /work/pi
t1_train() {
  ( cd $K && HF_HUB_CACHE=$K/finals_pi/model_weights/hf_cache/hub HF_HUB_OFFLINE=1 PARC_REC_JOINT=1 PARC_SAVE_NOW_FLAG=/work/.save_now_$TAG1 \
      $PY work/train_sft_pi05_fast.py --policy /work/r3t1ms_c14000/policy --data $MIX1 --labels $K/work/pool_labels.csv --holdout 0 \
      --holdout-file /work/holdout_none.txt --device cuda --suffix-dtype fp32 --lr 1.25e-5 --surface expert --k-noise 1 --batch 8 "$@" )
}
if [ ! -f $ST/t1_mix ]; then
  say "2) T1 の配合(Mac と同じ引数)"
  : > /work/holdout_none.txt
  $PY $K/oft_gpu/make_mix.py --leg bal --cap 3000 --max-dup 1 --task-cap 0 --cats "Background Textures,Light Conditions" \
    --jerk-drop 0 --l90-share 0 --ruler-init-min 0 --sources $P/r3gen/dgte_t1sm4 --jerk-cache /work/pi/jerk_cache_t1.json --tc $TC \
    --out $MIX1 --meta-out /work/pi/mix_meta_$TAG1.json > $P/r3_mix_$TAG1.log 2>&1 || { say "★ T1 make_mix"; tail -5 $P/r3_mix_$TAG1.log; }
  $PY $K/oft_gpu/boost_select.py $MIX1 3 >> $P/r3_mix_$TAG1.log 2>&1 || say "★ T1 boost"
  # Mac の表と照合(パスの違いを除いて、全部の JSON(BOOST・GROUPS・各群の SELECT = 倍率)と MIX.md の数字の行が一致すること)
  # ★ 11/03 初版は BOOST/GROUPS だけを見ていて、倍率 ×4 の配合も「一致」と判定した(倍率は各群の SELECT.json に入る)→ 全 JSON に
  if $PY - $MIX1 $K/ref <<'PYC'
import json, re, sys, glob, os
a, b = sys.argv[1:3]
norm = lambda s: re.sub(r"/[^\s\"']*/(r3gen|mix)[^\s\"']*", "<p>", s)
def js(d):
    return {os.path.relpath(f, d): norm(json.dumps(json.load(open(f)), sort_keys=True)) for f in glob.glob(d + "/**/*.json", recursive=True)}
ja, jb = js(a), js(b); ok = True
if set(ja) != set(jb):
    print("  JSON の顔ぶれが違う:", sorted(set(ja) ^ set(jb))); ok = False
for k in sorted(set(ja) & set(jb)):
    if ja[k] != jb[k]:
        print("  違う:", k); ok = False
mx = [l for l in open(f"{a}/MIX.md") if re.search(r"\d", l)]; my = [l for l in open(f"{b}/MIX.md") if re.search(r"\d", l)]
if [norm(l) for l in mx] != [norm(l) for l in my]:
    print("  違う: MIX.md の数字の行", len(mx), len(my)); ok = False
print(f"  照合: JSON {len(ja)} 個")
sys.exit(0 if ok else 1)
PYC
  then touch $ST/t1_mix; say "   T1 の配合は Mac と一致"
  else say "★ T1 の配合が Mac と違う → T1 は学習しない(T2 は続ける)"; fi
fi
if [ -f $ST/t1_mix ] && [ ! -f $ST/t1_bench ]; then
  say "   T1 の 20 step ベンチ"
  t1_train --bench 20 --out /work/pi/bench_$TAG1 > $P/bench_$TAG1.log 2>&1
  if grep -q "ベンチ完了" $P/bench_$TAG1.log; then grep -aE "秒/step|本/秒|学習対象" $P/bench_$TAG1.log | tail -3; touch $ST/t1_bench
  else say "★ T1 のベンチが通らない → T1 は学習しない"; grep -aE "Error|Traceback|memory" $P/bench_$TAG1.log | tail -3; fi
  rm -rf /work/pi/bench_$TAG1
fi
T1P=""
if [ -f $ST/t1_bench ] && [ ! -f $RUN1/checkpoint/model.safetensors ]; then
  say "   T1 学習 14k step(ckpt 7k)"
  t1_train --steps 14000 --ckpt-steps 7000 --resume-dir $P/resume_r3/$TAG1 --save-full --out $RUN1 >> $P/r3_train_$TAG1.log 2>&1 &
  T1P=$!; sleep 240   # 学習が GPU に載ってから練習のサーバを足す
fi

# ---- 3) T2 の練習(先生は並走)----
if [ ! -f $ST/roll ]; then
  touch $P/dag_t2_more
  TS=${POD_TS:-$(( CPUS / 4 ))}; [ $TS -lt 3 ] && TS=3; [ $TS -gt 10 ] && TS=10
  say "   CPU $CPUS(cgroup)・スレッド $OMP_NUM_THREADS"
  say "3) T2 の練習(サーバ ${POD_PAR:-4} 本・先生 $TS 本・${POD_ROLL_H:-7.5}h で打ち切り)"
  DAG_CKPT=/work/t2_41k/policy DAG_MODEL_ID=r3t2m4c41000_G DAG_CAND=dgte_t2sm2 DAG_RULER=r3t2m_memE.txt DAG_PAR=${POD_PAR:-4} DAG_TS=$TS \
    DAG_GPU_MIB=${POD_GPU_MIB:-14000} DAG_UNTIL=$(( $(date +%s) + $(echo "${POD_ROLL_H:-7.5} * 3600" | bc | cut -d. -f1) )) DAG_TUNTIL=$(( DEADLINE - 4 * 3600 )) \
    bash $K/oft_gpu/dag_t2_roll.sh >> $P/dag_t2_roll.log 2>&1
  touch $ST/roll; say "   練習おわり: 記録 $(ls $P/r3gen/dagt2_roll | grep -c npz$) 本・先生の成功 $(ls $P/r3gen/dagt2_tchr_roll 2>/dev/null | grep -c npz$) 本"
fi

# ---- 2') T1 の後始末(練習の間に終わっているはず)----
t1_export() {
  [ -n "$T1P" ] && wait $T1P
  for d in $RUN1/ckpt_7000 $RUN1/checkpoint; do
    n=$(basename $d); [ "$n" = checkpoint ] && n=14000
    [ -f $ST/hfx_${TAG1}_$n ] && continue
    [ -f $d/model.safetensors ] || { say "★ $d が無い"; continue; }
    rm -rf /work/exp_$TAG1/expert_$n
    $PY $K/oft_gpu/export_expert.py $d /work/exp_$TAG1/expert_$n && HF_TOKEN=$(cat $P/.hf_token_models) $PY - /work/exp_$TAG1/expert_$n "pi/r3/${TAG1}p/expert_$n" <<'PYU' && touch $ST/hfx_${TAG1}_$n && say "   T1 expert_$n → HF pi/r3/${TAG1}p/"
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path=sys.argv[1], path_in_repo=sys.argv[2], repo_id="HF_MODELS_USER/parc2026-models", repo_type="dataset", commit_message=f"pod1103 {sys.argv[2]} (expert only)")
PYU
  done
}
[ -f $ST/t1_bench ] && t1_export

# ---- 4) 通しの手本 → 平滑化 ----
if [ ! -f $ST/fill ] && [ "$(date +%s)" -lt $((DEADLINE - 3 * 3600)) ]; then
  say "4) 先生の出力 → 通しの手本 → 平滑化"
  SM_PAR=${POD_SM_PAR:-8} bash $K/oft_gpu/dag_fill_chain.sh dagt2_tchr_roll:r3gen/dagt2_roll:dagt2_fill_41k:50 >> $P/dag_fill_chain.log 2>&1
  touch $ST/fill; say "   平滑化おわり: ppds50 $(ls $P/r3gen/ppds50_i0 2>/dev/null | wc -l)・51 $(ls $P/r3gen/ppds51_i0 2>/dev/null | wc -l)・52 $(ls $P/r3gen/ppds52_i0 2>/dev/null | wc -l)・通し $(ls $P/r3gen/dagt2_fill_41k 2>/dev/null | wc -l)"
  # 手本(npz)は HF へ退避(Mac で数え直し・次の機械で使う)
  ( cd $P/r3gen && tar -cf /work/dagt2_41k_fill.tar dagt2_fill_41k ppds50_i0 ppds51_i0 ppds52_i0 2>/dev/null )
  HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj='/work/dagt2_41k_fill.tar', path_in_repo='data/pod1103/dagt2_41k_fill.tar', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset')" \
    && say "   手本の tar → HF data/pod1103/" || say "★ 手本の tar を HF へ上げられない"
fi

# ---- 5) T2 の学習 ----
if [ -f $HOME/r3x/pod1103/t2train.sh ] && [ ! -f $ST/t2train ]; then
  say "5) T2 の学習(t2train.sh)"
  POD_DEADLINE=$DEADLINE bash $HOME/r3x/pod1103/t2train.sh >> $P/t2train.log 2>&1 && touch $ST/t2train
fi
say "POD_RUN_DONE"
[ "${POD_AUTOSTOP:-1}" = 1 ] && pod_stop "本体が終わった"
