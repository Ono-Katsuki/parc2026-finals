#!/bin/bash
# ★ 10/30 r3t1m: T1 の全手本を π に覚えさせる(r3_pi.sh の 2 レーン、TAG=r3t1m)。記録 records/2026-10-30/r3x.md。
#   手本 = 平均化 OFT の採点条件の成功(r3gen/dgte_i0 の T1)+ 先生の穴埋め(r3gen/tfill_i0)。1 課題 1 本・init 0・seed 42。
#   密度は 1 課題 約 390 点(r3mem は 450 で d50 1/4): 約 1,970 課題 × 390 / batch 8 ≈ 96k step。ckpt 24,000 ごと。
#   ★ 同じ box の 24h の上限(10/31 09:18 JST)に収めるため 110k → 96k(0.36 秒/step で約 9.6h + 最後の物差し 1h)。
#   物差し memE = T1 全 2,218 課題から無作為の 400(r3t1m_select.py、学習した課題も穴もそのままの割合)を init 0 で。
#     memE(seed 42)と memG(初期ノイズ固定)を、π ベースと対で。memR(RTC)は r3t1m だけ。R1+gvSS(提出中の T1)との比べは OFT のサーバで別に(Mac で同じ 400 課題)。
#   前提: kit・LIBERO-plus・assets 263・π の準備済み(同じ box の r3mem の評価で済んでいる)、~/r3x の上書き(make_mix の tfill_・r3_pi.sh の mem 物差し)
P=$HOME/data/parc
n=$(ls "$P"/r3gen/dgte_i0/*.npz 2>/dev/null | wc -l); [ "$n" -gt 0 ] || { echo "★ r3gen/dgte_i0 が空 → 起動しない"; exit 1; }
# ★ 10/30 15:5x 手本の置き場はあるものだけ(dggv_i0 = R1+gvSS で埋めた T1 の穴、切り替え後に増える。T2 の分は --cats で落ちる)
# ★ 10/30 夜 手本の移植(tpl*_i0、r3_transplant.sh)も足す。LIBERO-90 の移植(名前に 90)は課題表 tc.json に無いので入れない
POOLS=""; for d in dgte_i0 tfill_i0 dggv_i0 $(cd "$P/r3gen" && ls -d tpl*_i0 2>/dev/null | grep -v 90); do n=$(ls "$P"/r3gen/$d/*.npz 2>/dev/null | wc -l); echo "r3gen/$d: $n 本"; [ "$n" -gt 0 ] && POOLS="$POOLS $d"; done
POOLS=${POOLS# }
[ -s "$P/r3t1m_memE.txt" ] || { echo "★ 物差し $P/r3t1m_memE.txt が無い(r3t1m_select.py)→ 起動しない"; exit 1; }
grep -q 'startswith("dggv")' /work/kit/oft_gpu/make_mix.py && grep -q 'mem\[SNMRABGHVW\]' /work/kit/oft_gpu/r3_pi.sh \
  || { echo "★ kit の make_mix.py / r3_pi.sh が r3t1m 用でない(~/r3x から写す)→ 起動しない"; exit 1; }
[ -f /work/kit/finals_pi/model_weights/policy/model.safetensors ] || rm -f "$P/stamps/p00_r3_prep"
export TAG=r3t1m R3_SOURCES=none R3_GEN_POOLS="$POOLS" R3_CATS='Background Textures,Light Conditions' \
       R3_STEPS=${R3T1M_STEPS:-96000} R3_CKPT_EVERY=${R3T1M_CKPT:-24000} R3_HF_EVERY=48000 R3_EVAL_SETS='memE memG memR' R3_BASE_SETS="memE memG${MEMT:+ memT}" R3_NO_GEN=1 \
       R3_JERK_DROP=0 R3_RULER_INIT_MIN=0   # ★ 手本は全部(先生の区間は jerk が高いので既定の jerk 上位 25% 落としだと穴埋めが消える)・物差しの課題も init 0 のまま学習
# ★ 関節も記録(collect_dpo の PARC_REC_JOINT=1)→ 採点の滑らかさの項(手先・関節の jerk・経路・SPARC・step、work/te_summary.py)を手元で出せる。memR = RTC(後処理)
export PARC_REC_JOINT=1
# ★ 提出中の T1(R1+gvSS)を同じ 400 課題・同じ box で先に(OFT サーバ 5 本で約 15 分、π の学習の前 = GPU が空いている間)。
#   r3_datagen.sh のつまみ版(r3_datagen_k.sh、動いているデータ作りの元ファイルは書き換えない)で、出力 r3gen/evr1gv_i0(関節も記録)
if [ ! -f "$P/stamps/r3dg_evr1gv_i0" ]; then
  cp ~/r3x/r3_datagen_k.sh /work/kit/oft_gpu/r3_datagen_k.sh
  mkdir -p /work/kit/finals_gvss && cp ~/r3x/finals_gvss_policy_server.py /work/kit/finals_gvss/policy_server.py
  echo "R1+gvSS × memE(400 課題)$(date '+%H:%M:%S UTC')"
  ( export DG_GEN=evr1gv DG_SERVER=/work/kit/finals_gvss/policy_server.py DG_TASKS=$P/r3t1m_memE.txt DG_PASSES=0 DG_MODEL_ID=r1_f5rep27k_gvss \
           DG_END_BY=$(( $(date +%s) + 3600 )) PARC_REC_JOINT=1
    cd /work && bash /work/kit/oft_gpu/r3_datagen_k.sh >> $P/r3dg_evr1gv.log 2>&1 )
  grep -E '##########' $P/r3dg_evr1gv.log | tail -2; echo "evr1gv_i0: $(ls $P/r3gen/evr1gv_i0/*.npz 2>/dev/null | wc -l) 本"
fi
# ★ 10/30 17:2x ユーザーの指示→ 穴埋めの作り手を増やす: 評価レーンが学習の最初の ckpt まで空く間に、
#   T2 の穴(平均化 OFT・先生・gvSS のどれも成功していない課題、不可能の基タスクを除く)を π ベースで 1 本ずつ(memT)。成功はそのまま手本(π は RIS に強い)
$HOME/venv_parc/bin/python - "$P" <<'PYT'
import json, sys, glob, os
sys.path[:0] = ["/work/kit/work/teacher", "/work/kit", "/work/kit/work"]
from tv1_common import stem_for, UNSOLV
import numpy as np
P = sys.argv[1]
cat = {r["name"]: r["category"] for rows in json.load(open("/work/kit/work/evalcfg/tc.json")).values() for r in rows}
ok = set()
for g in ["dgte_i0", "tfill_i0", "dggv_i0"] + sorted(os.path.basename(d) for d in glob.glob(f"{P}/r3gen/tpl*_i0")):
    for f in glob.glob(f"{P}/r3gen/{g}/*.npz"):
        try: m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception: continue
        e = m["episodes"][0]
        if e.get("success") and not e.get("collided"): ok.add(m["task_id"])
T2 = ("Robot Initial States", "Sensor Noise", "Camera Viewpoints", "Objects Layout")
xs = sorted(t for t, c in cat.items() if c in T2 and t not in ok and stem_for(t) not in UNSOLV)
open(f"{P}/r3t1m_memT.txt", "w").write("\n".join(xs) + "\n")
print(f"memT(T2 の穴、不可能を除く): {len(xs)} 課題", flush=True)
PYT
[ -s "$P/r3t1m_memT.txt" ] && MEMT=1 && export R3_BASE_SETS="memE memG memT"
echo "r3t1m: T1 の全手本 × ${R3_STEPS} step(ckpt 毎 ${R3_CKPT_EVERY})・物差し memE/memG/memR(400 課題)$(date '+%H:%M:%S UTC')"
bash /work/kit/oft_gpu/launch_r3pi.sh
