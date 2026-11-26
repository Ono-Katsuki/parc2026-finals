#!/bin/zsh
# ★ 11/21 測定専用: T3 の小さい方策(提出の形の置き場。既定 work/t3sub_kzps)を T1 / T2 の物差しの課題に当てる(mac_memg.sh と同じ組: 公式の通信・seed 42・init 0・1 本)。
#   目的: 「T3 の成功 1 本の点が低いのは動きのせいか(H1)、T3 の正規化が別か(H2)」を LB の T1 の枠で測る前の下見(r3x 11/21 07:56)。
#   見るもの: (1) T1 の課題で成功する割合(低ければ LB には出さない)、(2) π と両方成功した同じ課題での項目の比(同じ課題なら必要な経路が同じ)。
#   サーバは環境変数なしで起動(採点と同じ)。Mac は照明の変種の一部を真っ黒に描く → light の課題は割り引いて読む。
#   usage: t1x.sh <名前> <課題の txt> <本数> [サーバの置き場]   出力 work/t2eval/res_<名前>/(課題ごとの npz)  印 T1X_DONE
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre || exit 1
NAME=$1; TF=$2; N=$3; D=${4:-work/t3sub_kzps}; PORT=${T1X_PORT:-9181}; KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; R=work/t2eval; L=$R/.mac_busy
[ -f $D/policy_server.py ] && [ -d $D/model_weights ] || { echo "★ サーバの置き場が無い $D"; exit 1; }
[ "$(grep -c . $TF)" = "$N" ] || { echo "★ $TF が $N 行でない"; exit 1; }
OUT=$R/res_$NAME; [ -e $OUT ] && { echo "★ 出力先がもうある $OUT"; exit 1; }
until ( set -o noclobber; echo "t1x $$" > $L ) 2>/dev/null; do sleep 20; done
mkdir -p $OUT work/t1csv
( cd $D && exec env -i HOME=$HOME PATH=/usr/bin:/bin $KIT/venv/bin/python policy_server.py --port $PORT ) > $R/srv_$NAME.log 2>&1 < /dev/null &
SP=$!; trap "kill $SP 2>/dev/null; rm -f $L" EXIT
ok=0; for t in $(seq 60); do curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }; sleep 10; done
[ $ok = 1 ] || { echo "★ サーバが起動せず停止"; tail -5 $R/srv_$NAME.log; exit 1; }
echo "$(date +%H:%M) t1x $NAME: $N 課題 × 1 本(seed 42・init 0)サーバ $D"; t0=$(date +%s)
env MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    PARC_REC_JOINT=1 PARC_EVAL=1 PARC_POLICY_URL=http://127.0.0.1:$PORT PARC_POLICY_PROTO=official PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 \
    PARC_TC=work/evalcfg/tc.json PARC_TASKS=$TF PARC_OUT=$OUT PARC_MODEL_ID=${D:t} PARC_T1_TASKS_CSV=work/t1csv/t1x_$NAME.csv \
    caffeinate -i ./venv/bin/python work/collect_dpo.py 1 $N > $R/col_$NAME.log 2>&1 < /dev/null
rc=$?
./venv/bin/python - $OUT <<'EOF'
import sys, json, glob, numpy as np
ok = dn = n = 0; rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); e = m["episodes"][0]; n += 1
    s = bool(e.get("success")); c = bool(e.get("collided")); ok += s; dn += bool(e.get("done", s))
    rows.append((m["task_id"][:90], "成功" if s else ("衝突" if c else "×"), e.get("steps")))
for r in rows: print(f"{r[0]:90s} {r[1]} {r[2]}")
print(f"合計 成功 {ok} / {n}")
EOF
echo "$(date +%H:%M) rc=$rc $(( ($(date +%s) - t0) / 60 )) 分"
echo "T1X_DONE $NAME"
