#!/bin/bash
# ★ 10/31 r3t1ms: r3t1m 96k の続きを、平滑化した T1 の手本で学習する(項目 3「滑らかさ」)。記録 records/2026-10-30/r3x.md。
#   覚えた π は手本の滑らかさを写す(r3mem: jerk ×0.4 が学習外の init にも移った)→ 手本を σ 2.5/1.5/1.0 で均して再生で確かめた版
#   (r3_smooth_sel.sh dgte_t1sel → r3gen/ppds8〜10_i0、どの σ でも失敗した課題は元の手本)に置き換え、96k から続きを学習する(作り直すより安い)。
#   r3t2m(r3_pi.sh の 2 レーン)と同じ GPU で並走する(r3t2m の学習 20GB + 評価レーン 約 31GB + これ 約 20GB + 評価 約 31GB < 98GB)。
#   r3_pi.sh の印・置き場・ポート(8460〜)とは重ねない: 学習は train_sft_pi05_fast.py を直接(再開点なし = .save_now に反応しない)、
#   評価はサーバ 3 本を 8560〜(採点と同じく env なし + 固定ノイズだけ)、結果は results/r3_r3t1msc<N>_mem{G,E}。比べは oft_gpu/r3t1m_compare.py。
#   ★ 判定(事前に書く、結果を見る前): memG(T1 400 課題・init 0・固定ノイズ)で 96k(351)と課題ごとの対で。
#     採用 = 成功が落ちない(失 − 得 ≤ 4、かつ 96k 側に符号検定 p<0.05 でない)かつ 両方成功の対で手先 avg jerk と関節 avg jerk の中央がどちらも 5% 以上下がる。
#     採用なら T1 の提出候補を r3t1ms に替え(提出はユーザーの了承の後)、T2(r3t2m)も平滑化した手本へ切り替える。memE は参考(ノイズ毎回で揺れる)。
#   lr は r3t2m を途中で切り替えるときの条件(200k の cosine の 100k 付近 = 1.25e-5 から 0 へ・1 課題 100〜150 点)に寄せた。
#   usage: setsid nohup bash ~/r3x/launch_r3t1ms.sh >> ~/data/parc/r3t1ms.log 2>&1 < /dev/null &
#   ★ 11/02 次の箱の r3t1ms2 用のつまみ(既定は従来どおり): R3T1MS_SKIP(選び出しで外す置き場。方策自身の練習 dagt1_roll・dagt2_roll と古い選び出しを外す)・
#     R3T1MS_BOOST(配合の後に oft_gpu/boost_select.py で新しい手本 = ラメキン・DAgger の直しを K 倍)・
#     R3T1MS_T2TAG / R3T1MS_BUSY_PORTS(並走する T2 の学習の TAG と評価サーバのポート。r3t2m3 なら r3t2m3 / 8471)。学習率と step はユーザーと決める。
set -uo pipefail
P=$HOME/data/parc; KIT=/work/kit; LP=/work/LIBERO-plus; PY=$HOME/venv_pi/bin/python; TC=$KIT/work/evalcfg/tc.json
TAG=${TAG:-r3t1ms}; RUN=/work/pi/runs/pi_$TAG; MIX=/work/mix_r3_$TAG; W=/work/pi_$TAG; mkdir -p "$RUN" "$W" "$P/results" "$P/evalpart"
BASE=${R3T1MS_BASE:-/work/pi/runs/pi_r3t1m/ckpt_96000}
STEPS=${R3T1MS_STEPS:-28000}; CKS=${R3T1MS_CKPT:-14000}; LR=${R3T1MS_LR:-1.25e-5}; PORT0=${R3T1MS_PORT0:-8560}; PAR=${R3T1MS_PAR:-3}
SETS=${R3T1MS_SETS:-memG}; SRC=${R3T1MS_SRC:-dgte_t1sm}
[ "$SETS" = none ] && SETS=""   # ★ 11/02 学習だけ(評価は学習が終わってから同じ起動をもう一度、学習 3 本の間は評価サーバを増やさない)   # ★ 10/31 memE は参考なので既定から外した(T3 を早く起こすため)
say() { echo -e "\n########## $(date '+%m/%d %H:%M') $TAG: $* ##########"; }
[ -f "$BASE/model.safetensors" ] || { say "★ 出発点 $BASE が無い"; exit 1; }
[ -s "$P/r3t1m_memE.txt" ] || { say "★ 物差し $P/r3t1m_memE.txt が無い"; exit 1; }
# 前提の印: R3T1MS_NEED="<ログ>:<文字列>"(★ 10/31 r3t1ms2 は 2 周目の平滑化 ~/r3x/smsel_t1b.log:SMOOTH_SEL_DONE dgte_t1sm)
NEED=${R3T1MS_NEED:-$HOME/r3x/smsel_chain.log:SMOOTH_SEL_DONE dgte_t1sel}
grep -q "${NEED#*:}" "${NEED%%:*}" || { say "★ 平滑化が終わっていない(${NEED%%:*} に「${NEED#*:}」が無い)"; exit 1; }
for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *"--out $RUN"*) say "★ 既に学習が動いている: ${p#/proc/} → 重ねない"; exit 1;; esac; done
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1 PARC_REC_JOINT=1
export HF_HUB_CACHE=/work/hf HF_HOME=/work/hf

# --- 1) 手本: 平滑化した版(ppds*)を優先する選び出し → 配合(r3_pi.sh と同じ引数、元は選び出しの置き場だけ)---
if [ ! -f "$MIX/GROUPS.json" ]; then
  say "選び出し → $SRC"
  # ★ 10/31 R3T1MS_PREFER: 先に選ぶ置き場(r3t1ms2 は 2 周目の ppds14〜16)。無い課題は ppds* の jerk 最小 → 他の jerk 最小(r3t1ms と同じ)
  ~/venv_parc/bin/python ~/r3x/r3_select_demos.py "$P" "$TC" --cats "Background Textures,Light Conditions" --out "$SRC" --skip "${R3T1MS_SKIP:-_smooth_src,evr1gv_i0}" ${R3T1MS_PREFER:+--prefer "$R3T1MS_PREFER"} | tail -4
  "$PY" "$KIT/oft_gpu/make_mix.py" --leg bal --cap 3000 --max-dup 1 --task-cap 0 --cats "Background Textures,Light Conditions" \
    --jerk-drop 0 --l90-share 0 --ruler-init-min 0 --sources "$P/r3gen/$SRC" --jerk-cache "$W/jerk_cache.json" --tc "$TC" \
    --out "$MIX" --meta-out "$W/mix_meta.json" > "$P/r3_mix_$TAG.log" 2>&1 || { say "★ make_mix 失敗"; tail -20 "$P/r3_mix_$TAG.log"; exit 1; }
  cp "$MIX/MIX.md" "$P/r3_mix_$TAG.md"; cat "$MIX/GROUPS.json"; echo
  if [ -n "${R3T1MS_BOOST:-}" ]; then
    "$PY" "$KIT/oft_gpu/boost_select.py" "$MIX" "$R3T1MS_BOOST" || { say "★ 新しい手本の倍率を掛けられない → 起動しない"; exit 1; }
  fi
fi
[ -z "${R3T1MS_BOOST:-}" ] || [ -f "$MIX/BOOST.json" ] || { say "★ R3T1MS_BOOST を指定したのに $MIX に BOOST.json が無い → 起動しない"; exit 1; }

# --- 2) 学習(背景で。ckpt は $RUN/ckpt_<N>、最終は $RUN/checkpoint)---
TP=""
if [ ! -f "$RUN/checkpoint/model.safetensors" ]; then
  CK=""; for s in $(seq "$CKS" "$CKS" $((STEPS - 1))); do CK="$CK,$s"; done
  say "学習 $BASE → $STEPS step(lr $LR・ckpt ${CK#,}・batch 8・expert)"
  ( cd "$KIT" && PARC_SAVE_NOW_FLAG=/work/.save_now_$TAG "$PY" work/train_sft_pi05_fast.py --policy "$BASE" --data "$MIX" \
      --labels "$KIT/work/pool_labels.csv" --holdout 0 --holdout-file "$W/holdout_none.txt" --device cuda --suffix-dtype fp32 \
      --lr "$LR" --surface expert --k-noise 1 --batch 8 --steps "$STEPS" ${CK:+--ckpt-steps "${CK#,}"} --save-full --out "$RUN" ) >> "$P/r3_train_$TAG.log" 2>&1 &
  TP=$!
fi

# --- 3) 評価(ckpt ができるたびに、学習と並走)---
srv_dir() {  # srv_dir <k> <ckpt>
  local d=$W/srv_$1
  rm -rf "$d"; mkdir -p "$d/model_weights"
  cp "$KIT/finals_pi/policy_server.py" "$d/"; ln -s "$KIT/finals_pi/vendor" "$d/vendor"; ln -s "$2" "$d/model_weights/policy"
  ln -s "$KIT/finals_pi/model_weights/hf_cache" "$d/model_weights/hf_cache"
  echo "$d"
}
# ★ GPU の見積もり: r3t2m 学習 20GB + これの学習 20GB + 評価 1 組(サーバ 3 本)約 31GB + 描画 数 GB。評価が 2 組重なると 100GB を超え、
#   学習のほうが OOM で落ちうる → r3t2m の評価レーン(8460〜)が動いている間と、r3t2m の次の ckpt(5 万ごと)まで R3T1MS_GAP 分を切っている間は始めない
lane_busy() { local pt; for pt in ${R3T1MS_BUSY_PORTS:-8460 8461 8462}; do curl -s -o /dev/null -m 3 "http://127.0.0.1:$pt/health" && return 0; done; return 1; }
mins_to_next_ck() {  # r3t2m の学習ログの最後の行から、次の ckpt までの分(「残り N分」を step で按分)
  local l
  l=$(tail -c 3000 "$P/r3_train_${R3T1MS_T2TAG:-r3t2m}.log" 2>/dev/null | tr '\r' '\n' | grep -E '^\[sft\] [0-9]+/[0-9]+ .*残り [0-9]+分' | tail -1)
  [ -n "$l" ] || { echo 9999; return; }
  echo "$l" | sed -E 's/^\[sft\] ([0-9]+)\/([0-9]+) .*残り ([0-9]+)分.*/\1 \2 \3/' | {
    read -r n tot rem
    nx=$(( (n / ${R3T2M_CKPT:-50000} + 1) * ${R3T2M_CKPT:-50000} )); [ "$nx" -gt "$tot" ] && nx=$tot
    [ "$tot" -gt "$n" ] && echo $(( rem * (nx - n) / (tot - n) )) || echo 9999; }
}
ck_pending() {  # ★ 10/31 r3t2m の ckpt で評価(memE・memG)の印がまだ無いものがあるか。書かれた直後で評価レーンが拾う前も含む
  #   (10/31 06:41 に ckpt_50000 が書かれ、評価レーンが拾う前の 06:42 にこちらが評価を始めて重なった。次の ckpt までの分しか見ていなかった)
  local d n s
  for d in /work/pi/runs/pi_${R3T1MS_T2TAG:-r3t2m}/ckpt_*; do
    [ -f "$d/model.safetensors" ] || continue; n=${d##*_}
    for s in ${R3T2M_EVAL_SETS:-memE memG}; do [ -f "$P/stamps/r3e_${R3T1MS_T2TAG:-r3t2m}c${n}_$s" ] || return 0; done
  done
  return 1
}
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
SRV_MIB=${R3T1MS_SRV_MIB:-18000}   # ★ 10/31 π の評価サーバ 1 本(実測 10.1GB、1 本だけのとき 17.6GB があった → 多めに)
wait_gpu_window() {   # 評価を始めてよいまで待ち、使える並列数を EPAR に入れる(T3 と同じ GPU のときは空きで 1 本に落ちる)
  local m f
  while :; do
    m=$(mins_to_next_ck); f=$(gpu_free)
    if ! lane_busy && ! ck_pending && [ "$m" -ge "${R3T1MS_GAP:-70}" ] && [ "${f:-0}" -ge $((SRV_MIB + 4000)) ]; then
      EPAR=$PAR; while [ "$EPAR" -gt 1 ] && [ "$f" -lt $((EPAR * SRV_MIB + 4000)) ]; do EPAR=$((EPAR - 1)); done
      return 0
    fi
    sleep 120
  done
}
eval_one() {  # eval_one <ckpt> <名前> <memG|memE>
  local ck=$1 name=$2 set=$3 k pids=() srvs=() genv=() unset_env
  local out=$P/evalpart/r3_${name}_$set tf=$P/r3t1m_memE.txt
  [ -f "$P/results/r3_${name}_$set/DONE" ] && return 0
  [ "$set" = memG ] && genv=(PARC_GOLDEN=0)
  wait_gpu_window
  cd "$KIT"
  mkdir -p "$out" "$W/shard"; rm -f "$W/shard/${name}_${set}_"*.txt
  awk -v n="$EPAR" -v d="$W/shard/${name}_${set}_" '{ print > (d (NR-1) % n ".txt") }' "$tf"
  # サーバは採点と同じく env なし(PARC_*・HF_*・MUJOCO_*・PYOPENGL_*・PYTHONPATH を外す)+ memG のときだけ固定ノイズ
  unset_env=$(env | cut -d= -f1 | grep -E '^(PARC_|HF_|MUJOCO_|PYOPENGL_|PYTHONPATH$)' | sed 's/^/-u /' | tr '\n' ' ')
  say "評価 $name × $set(サーバ $EPAR 本・$PORT0〜、GPU の空き $(gpu_free) MiB)"
  for k in $(seq 0 $((EPAR - 1))); do
    local sd; sd=$(srv_dir "$k" "$ck")
    env $unset_env "${genv[@]}" "$PY" "$sd/policy_server.py" --port $((PORT0 + k)) > "$P/r3srv_${name}_${set}_$k.log" 2>&1 & srvs+=($!)
  done
  for k in $(seq 0 $((EPAR - 1))); do
    for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$((PORT0 + k))/health" && break; grep -q Traceback "$P/r3srv_${name}_${set}_$k.log" && break; sleep 5; done
    [ -s "$W/shard/${name}_${set}_$k.txt" ] || continue
    env PARC_EVAL=1 PARC_POLICY_URL="http://127.0.0.1:$((PORT0 + k))" PARC_POLICY_PROTO=official PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 \
        PARC_TC="$TC" PARC_TASKS="$W/shard/${name}_${set}_$k.txt" PARC_OUT="$out" PARC_MODEL_PATH="$ck" PARC_T1_TASKS_CSV="$W/t1csv_${name}_${set}_$k.csv" \
        "$PY" "$KIT/work/collect_dpo.py" 1 "$(grep -c . "$W/shard/${name}_${set}_$k.txt")" > "$P/r3col_${name}_$set.log.$k" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for s in "${srvs[@]}"; do kill "$s" 2>/dev/null; wait "$s" 2>/dev/null; done
  local nt got; nt=$(grep -c . "$tf"); got=$(ls "$out" 2>/dev/null | grep -c npz)
  echo "  $name × $set: $got / $nt 課題"
  if [ "$got" -ge $((nt * 95 / 100)) ]; then
    rm -rf "$P/results/r3_${name}_$set"; cp -r "$out" "$P/results/r3_${name}_$set"; touch "$P/results/r3_${name}_$set/DONE"
  else
    echo "  ★ 欠けが多い → DONE を付けない"
  fi
}
evaluated=""
while :; do
  for d in "$RUN"/ckpt_* "$RUN/checkpoint"; do
    [ -f "$d/model.safetensors" ] || continue
    case $d in */checkpoint) n=$STEPS;; *) n=${d##*_};; esac
    case " $evaluated " in *" $n "*) continue;; esac
    sleep 60   # 書き終わりを待つ
    for s in $SETS; do eval_one "$d" "${TAG}c$n" "$s"; done
    evaluated="$evaluated $n"
    ~/venv_parc/bin/python ~/r3x/r3t1m_compare.py "$P" 2>&1 | grep -A10 -E "^-- ${TAG}c" | tail -60
  done
  if [ -n "$TP" ] && ! kill -0 "$TP" 2>/dev/null; then
    [ -f "$RUN/checkpoint/model.safetensors" ] && case " $evaluated " in *" $STEPS "*) break;; esac
    [ -f "$RUN/checkpoint/model.safetensors" ] || { say "★ 学習が最終 ckpt を書かずに終わった($P/r3_train_$TAG.log)"; break; }
  fi
  [ -z "$TP" ] && case " $evaluated " in *" $STEPS "*) break;; esac
  sleep 60
done
command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push ) 9>/work/.push.lock
say "R3T1MS_DONE"
