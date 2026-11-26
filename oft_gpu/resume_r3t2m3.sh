#!/bin/bash
# ★ 11/02 次の箱で r3t2m3(T2 の暗記 π: r3t2m 200k から 2.5e-5 で 100k step、11/01 14:55 UTC 起動)を再開点 ~/data/parc/resume_r3/r3t2m3 から続ける。
#   記録 records/2026-10-30/r3x.md「次の箱」。ユーザーの指示= T2 は学習量。
#   配合: 前の箱は /work/mix_r3_r3t2m2(dgte_t2sm から)を写していた → ここでは r3gen/dgte_t2sm2(11/02 の皿 27・ラメキン 144・椀 4・DAgger の直しを足した選び出し、
#     dry run で 5,713 課題)から r3_pi_v2.sh に作らせる(launch_r3t2m.sh と同じ make_mix の引数)。配合が変わる点は records に書く。
#   --policy は素の π(R3_POLICY_INIT なし): 学習面(expert)だけが再開点から戻る。TAG・R3_STEPS・R3_LR・ckpt の間隔は前の箱と同じ。
#   ★ 11/02 ユーザーの指示: 均等の配合だと新しい手本(穴の手本・DAgger の直し)は 1 本あたり 0.2 回しか見られない
#   → 配合を先にここで作り(r3_pi_v2.sh と同じ make_mix の引数)、oft_gpu/boost_select.py で新しい手本だけ多重度を R3T2M3_BOOST 倍(既定 8)にしてから
#   レーンを起こす(r3_pi_v2.sh は GROUPS.json があれば make_mix を飛ばす)。
#   前提: ~/r3_boot3.sh で kit_overlay_1102 まで重ねてあること(r3_pi_v2.sh・r3_select_demos.py の --skip)。
#   ★ 11/02 評価は既定で memG だけ(固定ノイズで seed に依らない。box の残りが約 21h なので memE は外す。R3T2M3_EVAL_SETS で戻せる)。
#   usage: setsid nohup bash ~/r3x/resume_r3t2m3.sh >> ~/data/parc/r3t2m3.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_parc/bin/python; TC=$K/work/evalcfg/tc.json
T2CATS='Robot Initial States,Sensor Noise,Camera Viewpoints,Objects Layout'
say() { echo "$(date '+%m/%d %H:%M') resume_r3t2m3: $*"; }
running() { local p a; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null); case "$a" in *"$1"*) return 0;; esac; done; return 1; }
running "TAG=r3t2m3 " && { say "★ 既に r3t2m3 のレーンが動いている"; exit 1; }
[ -d "$P/resume_r3/r3t2m3" ] && [ -n "$(ls -A "$P/resume_r3/r3t2m3" 2>/dev/null)" ] || { say "★ 再開点 $P/resume_r3/r3t2m3 が無い(data-pull 済みか)"; exit 1; }
[ -f "$K/oft_gpu/r3_pi_v2.sh" ] && grep -q R3_POLICY_INIT "$K/oft_gpu/r3_pi_v2.sh" || { say "★ $K/oft_gpu/r3_pi_v2.sh が無い(kit_overlay_1102 を重ねたか)"; exit 1; }
grep -q -- "--skip" "$K/oft_gpu/r3_select_demos.py" || { say "★ r3_select_demos.py が古い"; exit 1; }
if [ -z "${R3_END_BY:-}" ] && [ -n "${OMNICAMPUS_SESSION_DEADLINE_CAP:-}" ]; then
  case $OMNICAMPUS_SESSION_DEADLINE_CAP in *[!0-9.]*) cap=$(date -d "$OMNICAMPUS_SESSION_DEADLINE_CAP" +%s 2>/dev/null);; *) cap=${OMNICAMPUS_SESSION_DEADLINE_CAP%.*};; esac
  [ -n "$cap" ] && export R3_END_BY=$(( cap - 2700 ))
fi
[ -n "${R3_END_BY:-}" ] || { say "★ R3_END_BY が決まらない → 起動しない"; exit 1; }
# 1) 選び出し(dgte_t2sm2、symlink)。古い選び出しの置き場は作り手から外す
SKIP=_smooth_src,evr1gv_i0,dagt1_roll,dagt2_roll,dgte_t1sm,dgte_t1sel,dgte_t2sm,dgte_t2sel,dgte_t1sm2
PREFER=ppds29_i0,ppds30_i0,ppds31_i0,ppds26_i0,ppds27_i0,ppds28_i0,dagt2_fill_memG,dagt2_fill_memE,ppds11_i0,ppds12_i0,ppds13_i0,tplcan_i0
if [ -z "$(ls "$P/r3gen/dgte_t2sm2" 2>/dev/null)" ]; then
  say "選び出し dgte_t2sm2"
  "$PY" "$K/oft_gpu/r3_select_demos.py" "$P" "$TC" --cats "$T2CATS" --out dgte_t2sm2 --skip "$SKIP" --prefer "$PREFER" || { say "★ 選び出しに失敗"; exit 1; }
fi
n=$(ls "$P/r3gen/dgte_t2sm2"/*.npz 2>/dev/null | wc -l); [ "$n" -gt 5000 ] || { say "★ dgte_t2sm2 が $n 本しか無い → 起動しない"; exit 1; }
[ -s "$P/r3t2m3_memE.txt" ] || cp "$P/r3t2m2_memE.txt" "$P/r3t2m3_memE.txt"
[ -s "$P/r3t2m3_memE.txt" ] || { say "★ 物差し $P/r3t2m3_memE.txt が無い"; exit 1; }
[ -f "$K/finals_pi/model_weights/policy/model.safetensors" ] || rm -f "$P/stamps/p00_r3_prep"   # 新しいインスタンスでは準備(素の π の重み)をやり直す
# 2) 配合をここで作って、新しい手本だけ重くする(r3_pi_v2.sh の make_mix と同じ引数: cap 3000・jerk-drop 0・l90-share 0・ruler-init-min 0)
MIX=/work/mix_r3_r3t2m3; PYV=$HOME/venv_pi/bin/python
if [ ! -f "$MIX/GROUPS.json" ]; then
  [ -f "$K/oft_gpu/boost_select.py" ] || { say "★ $K/oft_gpu/boost_select.py が無い"; exit 1; }
  mkdir -p /work/pi
  say "配合を作る(dgte_t2sm2)"
  "$PYV" "$K/oft_gpu/make_mix.py" --leg bal --cap 3000 --max-dup 1 --task-cap 0 --cats "$T2CATS" --jerk-drop 0 --l90-share 0 --ruler-init-min 0 \
    --sources "$P/r3gen/dgte_t2sm2" --jerk-cache /work/pi/jerk_cache.json --tc "$TC" --out "$MIX" --meta-out /work/pi/mix_meta_r3t2m3.json \
    > "$P/r3_mix_r3t2m3.log" 2>&1 || { say "★ make_mix 失敗"; tail -20 "$P/r3_mix_r3t2m3.log"; exit 1; }
  cp "$MIX/MIX.md" "$P/r3_mix_r3t2m3.md" 2>/dev/null
  "$PYV" "$K/oft_gpu/boost_select.py" "$MIX" "${R3T2M3_BOOST:-8}" || { say "★ 新しい手本の倍率を掛けられない → 起動しない"; exit 1; }
fi
[ -f "$MIX/BOOST.json" ] || { say "★ $MIX に BOOST.json が無い(倍率を掛けていない配合)→ 起動しない"; exit 1; }
ENVS="TAG=r3t2m3 R3_SOURCES=none R3_NO_GEN=1 R3_GEN_POOLS=dgte_t2sm2 R3_CATS='$T2CATS' R3_STEPS=${R3T2M3_STEPS:-100000} R3_LR=${R3T2M3_LR:-2.5e-5} R3_CKPT_EVERY=${R3T2M3_CKPT:-25000} R3_HF_EVERY=1000000000 R3_EVAL_SETS='${R3T2M3_EVAL_SETS:-memG}' R3_BASE_SETS='' R3_PORT0=8471 R3_EVAL_PAR=1 R3_JERK_DROP=0 R3_RULER_INIT_MIN=0 PARC_REC_JOINT=1"   # ★ 1 行で
say "起動(手本 $n 課題・締め切り $(date -u -d @"$R3_END_BY" '+%H:%M UTC')): $ENVS"
setsid nohup bash -c "cd /work && LANE=train $ENVS R3_END_BY=$R3_END_BY bash $K/oft_gpu/r3_pi_v2.sh" >> "$P/r3_lane_r3t2m3_train.log" 2>&1 < /dev/null &
setsid nohup bash -c "cd /work && LANE=eval $ENVS R3_EVAL_UNTIL=$R3_END_BY bash $K/oft_gpu/r3_pi_v2.sh" >> "$P/r3_lane_r3t2m3_eval.log" 2>&1 < /dev/null &
say "RESUME_R3T2M3_LAUNCHED"
