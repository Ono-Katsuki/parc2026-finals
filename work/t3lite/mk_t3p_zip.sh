#!/bin/zsh
# ★ 11/18 T3 LB 用 zip(t3sub_p = k の名前分岐を種類の網 kind3 に置き換えた版。gtrh は k と揺れの内: p 70 / k 77・73)。測定用の T3_KLOG 行は抜く。
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
S=work/t3sub_p1; Z=work/t3sub_p1.zip
rm -rf $S $Z; mkdir -p $S/model_weights
cp work/t3sub_p/requirements.txt $S/
grep -v T3_KLOG work/t3sub_p/policy_server.py | sed 's/^    CAMNET = False /    CAMNET = True  /' > $S/policy_server.py
grep -q '^    CAMNET = True' $S/policy_server.py || { echo "★ CAMNET の書き換え失敗"; exit 1; }
grep -q 'T3_CAMLOG' $S/policy_server.py && { echo "★ T3_CAMLOG が残っている"; exit 1; }
for f in work/t3sub_p/model_weights/*; do n=${f:t}; [ $n = qwen_req ] && continue; ln -s ${f:A} $S/model_weights/$n; done
grep -rl "/Users/" $S/policy_server.py $S/model_weights/*/config.json $S/model_weights/*.json 2>/dev/null && { echo "★ ユーザー名入りパス"; exit 1; }
( cd $S && zip -qr ../t3sub_p1.zip . ) || { echo "★ zip 失敗"; exit 1; }
./venv/bin/python validate_submission.py --static $Z 2>&1 | tail -3
unzip -l $Z | tail -1; ls -l $Z | awk '{print $5}'; shasum -a 256 $Z | cut -c1-64
echo "T3P_ZIP_DONE"
