#!/bin/zsh
# ★ 11/17 T3 LB 用 zip(t3sub_k = ft20v + dref9v + 作り直した視点の網 cam_net3、網は既定で入・聞き直し qwen_req は入れない)。
#   ユーザーの指示。素の対比較は 1 勝 4 敗のまま = 採用でなく「隠し課題に視点・摂動があるか」の測定。
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
S=work/t3sub_k1; Z=work/t3sub_k1.zip
rm -rf $S $Z; mkdir -p $S/model_weights
cp work/t3sub_k/requirements.txt $S/
sed 's/^    CAMNET = False /    CAMNET = True  /' work/t3sub_k/policy_server.py > $S/policy_server.py
grep -q '^    CAMNET = True' $S/policy_server.py || { echo "★ CAMNET の書き換え失敗"; exit 1; }
grep -q 'T3_CAMLOG' $S/policy_server.py && { echo "★ T3_CAMLOG が残っている"; exit 1; }
for f in work/t3sub_k/model_weights/*; do n=${f:t}; [ $n = qwen_req ] && continue; ln -s ${f:A} $S/model_weights/$n; done
grep -rl "/Users/" $S/policy_server.py $S/model_weights/*/config.json $S/model_weights/*.json 2>/dev/null && { echo "★ ユーザー名入りパス"; exit 1; }
( cd $S && zip -qr ../t3sub_k1.zip . ) || { echo "★ zip 失敗"; exit 1; }
./venv/bin/python validate_submission.py --static $Z 2>&1 | tail -3
unzip -l $Z | tail -1; ls -l $Z | awk '{print $5}'; shasum -a 256 $Z | cut -c1-64
echo "T3K_ZIP_DONE"
