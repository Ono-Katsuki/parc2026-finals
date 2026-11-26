#!/bin/bash
# ★ 11/20 重ねる版 kzp = khz(種類の頭 kh + 本・フライパンの向き ycb + 高さの止め ZC)+ 置く点の中央値(pj の差分 /root/sim/pj.diff)。Pod の測定専用の写し(提出には使わない)
set -e
cd /root/sim/pre/work
[ -e t3sub_s6q_ft23b_kzp ] && { echo "もうある"; exit 1; }
cp -a t3sub_s6q_ft23b_khz t3sub_s6q_ft23b_kzp
cd t3sub_s6q_ft23b_kzp
patch -p0 policy_server.py < /root/sim/pj.diff || true   # 記録行(T3_XLOG)の 1 か所だけ外れる → 下で入れる
rm -f policy_server.py.rej policy_server.py.orig
/root/simenv/bin/python - <<'PY'
p = "policy_server.py"; s = open(p).read()
a = '"ansf": ansf, "kdq"'; assert s.count(a) == 1; s = s.replace(a, '"ansf": ansf, "jev": jl, "kdq"')
open(p, "w").write(s); compile(s, p, "exec")
assert s.count("self.ZC") == 2 and "_YCHead" in s and "kh.pt" in s and "_Ptr" in s and "jl = None" in s
print("ok")
PY
cp ../t3sub_s6q_ft23b_pj/model_weights/jev_place.pt model_weights/
echo "khz との差の行数: $(diff ../t3sub_s6q_ft23b_khz/policy_server.py policy_server.py | grep -c '^[<>]')"
ls model_weights | tr '\n' ' '; echo
