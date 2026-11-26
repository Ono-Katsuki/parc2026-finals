#!/bin/bash
# ★ 10/30 夜 r3t2m: T2 の全手本を π に覚えさせる(r3_pi.sh の 2 レーン、TAG=r3t2m)。記録 records/2026-10-30/r3x.md。r3t1m(T1)の T2 版。
#   手本 = r3gen を横断して 1 課題 1 本(oft_gpu/r3_select_demos.py → r3gen/dgte_t2sel、symlink)。平滑化した手本(ppds*)を優先・残りは手先 jerk の小さい方。
#     作り手: 平均化 OFT・gvSS・先生の穴埋め・移植(見た目の変種・RIS は寄せてから)・最短路の先生(pp_direct・moka_direct)。全部 init 0・seed 42。
#   ★ 量: 5,380 課題 × 390 点 / batch 8 ≈ 26 万 step = 0.4 秒/step で約 29h → 1 セッション(24h)に入らない。R3T2M_STEPS で決める(既定 200,000)。
#     R3_END_BY を過ぎたら再開点を書いて抜ける(r3_pi.sh)→ 次のセッションで同じ TAG のまま続ける(再開点 $P/resume_r3/r3t2m)。
#   物差し memE = T2 全 6,275 課題から無作為の 400(r3t1m_select.py --tag r3t2m --cats T2)を init 0 で。memE(seed 42)・memG(初期ノイズ固定)を π ベースと対で。
#   R1+gvSS(R2 の T2 は gvP1 だが同じ OFT 系の基準として)を同じ 400 課題で先に(r3gen/evr1gv2_i0)。
#   ★ T1 の結果(r3t1m vs R1+gvSS、records の事前の判定)を見てから起動する。T1 で覚えた π が R1+gvSS に負けるなら、T2 も暗記の前提から見直す。
set -uo pipefail
P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python; TC=/work/kit/work/evalcfg/tc.json
T2CATS='Robot Initial States,Sensor Noise,Camera Viewpoints,Objects Layout'
cp ~/r3x/make_mix.py ~/r3x/r3_pi.sh ~/r3x/launch_r3pi.sh /work/kit/oft_gpu/ 2>/dev/null
# ★ 10/31 R3 は 1 セッション 24h: 再開点を書く時刻をセッションの上限(OMNICAMPUS_SESSION_DEADLINE_CAP)の 45 分前に(launch_r3pi.sh の既定は起動 + 11h20m)
if [ -z "${R3_END_BY:-}" ] && [ -n "${OMNICAMPUS_SESSION_DEADLINE_CAP:-}" ]; then
  case $OMNICAMPUS_SESSION_DEADLINE_CAP in *[!0-9.]*) cap=$(date -d "$OMNICAMPUS_SESSION_DEADLINE_CAP" +%s 2>/dev/null);; *) cap=${OMNICAMPUS_SESSION_DEADLINE_CAP%.*};; esac
  [ -n "$cap" ] && export R3_END_BY=$(( cap - 2700 ))
fi
grep -q 'END=${R3_END_BY:-' /work/kit/oft_gpu/launch_r3pi.sh || { echo "★ kit の launch_r3pi.sh が R3_END_BY を受けない(~/r3x から写す)→ 起動しない"; exit 1; }
grep -q 'startswith("ppd")' /work/kit/oft_gpu/make_mix.py && grep -q 'mem\[SNMRABGHVW\]' /work/kit/oft_gpu/r3_pi.sh \
  || { echo "★ kit の make_mix.py / r3_pi.sh が r3t2m 用でない(~/r3x から写す)→ 起動しない"; exit 1; }
# 手本を 1 課題 1 本に(起動の時点の全データから)
# ★ 10/31 見た目の変種の「はぐれ手本」(典型から 4cm 以上)は典型の行動列の移植(r3gen/tplcan_i0、r3_canon_plan.py)を先に選ぶ。R3T2M_PREFER= で外せる
#   LR6 の最短路の速い手本の移植(tplfast_i0、217 step)は手先 jerk 4.96(OFT の典型 1.85)なので既定では使わない。
#   96k で長い課題の時間切れが残っていたら R3T2M_PREFER=tplfast_i0,tplcan_i0 で起動する(records/2026-10-30/r3x.md)
# ★ 10/31 2 時台 長い課題の時間切れの中身は掴み損ねの繰り返し(成功時は手本と同じ速さ)。手本を ×1.25/1.1 に縮めた版も選択肢として作った:
#   r3gen/rtcan_i0(長い 5 基タスクの見た目の兄弟 847、典型を縮めて移植、847/847)・r3gen/rtsel_i0(T2 の RIS・物体配置の長い手本、323/461)。
#   手先 jerk は 1.2〜1.7 倍 → 既定では使わない。使うなら R3T2M_PREFER=rtcan_i0,rtsel_i0,tplcan_i0
# ★ 10/31 r3t1ms(T1 の手本を平滑化)が事前の判定で採用 → r3t2m も平滑化した手本(r3_smooth_sel.sh の ppds11〜13)へ 53,911 から切り替えた(r3t2m_switch.sh)。
#   既定はその続き: 元の優先順(tplcan_i0)の前に平滑化版を置いた選び出し dgte_t2sm。元の手本で続けるなら R3T2M_SEL=dgte_t2sel R3T2M_PREFER=tplcan_i0
SEL=${R3T2M_SEL:-dgte_t2sm}
PREFER=${R3T2M_PREFER-ppds11_i0,ppds12_i0,ppds13_i0,tplcan_i0}
$PY ~/r3x/r3_select_demos.py $P $TC --cats "$T2CATS" --out $SEL ${PREFER:+--prefer $PREFER} || { echo "★ 手本の選び出しに失敗 → 起動しない"; exit 1; }
n=$(ls $P/r3gen/$SEL/*.npz 2>/dev/null | wc -l); [ "$n" -gt 4000 ] || { echo "★ $SEL が $n 本しか無い → 起動しない"; exit 1; }
[ -s "$P/r3t2m_memE.txt" ] || $PY ~/r3x/r3t1m_select.py $TC $P --tag r3t2m --cats "$T2CATS"
[ -s "$P/r3t2m_memE.txt" ] || { echo "★ 物差し $P/r3t2m_memE.txt が無い → 起動しない"; exit 1; }
[ -f /work/kit/finals_pi/model_weights/policy/model.safetensors ] || rm -f "$P/stamps/p00_r3_prep"
export TAG=r3t2m R3_SOURCES=none R3_GEN_POOLS="$SEL" R3_CATS="$T2CATS" \
       R3_STEPS=${R3T2M_STEPS:-200000} R3_CKPT_EVERY=${R3T2M_CKPT:-50000} R3_HF_EVERY=100000 R3_EVAL_SETS='memE memG' R3_BASE_SETS="memE memG" R3_NO_GEN=1 \
       R3_JERK_DROP=0 R3_RULER_INIT_MIN=0
export PARC_REC_JOINT=1
if [ ! -f "$P/stamps/r3dg_evr1gv2_i0" ]; then
  cp ~/r3x/r3_datagen_k.sh /work/kit/oft_gpu/r3_datagen_k.sh
  mkdir -p /work/kit/finals_gvss && cp ~/r3x/finals_gvss_policy_server.py /work/kit/finals_gvss/policy_server.py
  echo "R1+gvSS × r3t2m の memE(400 課題)$(date '+%H:%M:%S UTC')"
  ( export DG_GEN=evr1gv2 DG_SERVER=/work/kit/finals_gvss/policy_server.py DG_TASKS=$P/r3t2m_memE.txt DG_PASSES=0 DG_MODEL_ID=r1_f5rep27k_gvss \
           DG_END_BY=$(( $(date +%s) + 3600 )) PARC_REC_JOINT=1
    cd /work && bash /work/kit/oft_gpu/r3_datagen_k.sh >> $P/r3dg_evr1gv2.log 2>&1 )
  echo "evr1gv2_i0: $(ls $P/r3gen/evr1gv2_i0/*.npz 2>/dev/null | wc -l) 本"
fi
echo "r3t2m: T2 の手本 $n 課題 × ${R3_STEPS} step(ckpt 毎 ${R3_CKPT_EVERY})・物差し memE/memG(400 課題)$(date '+%H:%M:%S UTC')"
bash /work/kit/oft_gpu/launch_r3pi.sh
