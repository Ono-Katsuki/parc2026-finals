#!/bin/zsh
# T3 用 π 提出 zip を Mac で作る(2026-09-11)。usage: make_t3pi_zip.sh <tag>  (work/sft_t3_<tag>/checkpoint を model_weights/policy に)
#   構成は finals_pi(予選提出と同じ): policy_server.py / requirements.txt / THIRD_PARTY_LICENSES.md / vendor / model_weights/{policy,hf_cache}
#   APFS のクローン(cp -c)で複製するのでディスクを食わない。出力 ~/Downloads/sub_t3pi_<tag>.zip と .sha256。20GB 上限を検査。
set -uo pipefail
cd ~/dev/PARC2026_pre
tag=${1:?tag}; ck=work/sft_t3_$tag/checkpoint; out=~/Downloads/sub_t3pi_$tag.zip
say() { echo "$(date '+%m/%d %H:%M') $*"; }
[ -f "$ck/model.safetensors" ] || { say "★ $ck が無い"; exit 1; }
stage=/tmp/sub_t3pi_$tag; rm -rf "$stage"; mkdir -p "$stage/model_weights"
for f in policy_server.py requirements.txt THIRD_PARTY_LICENSES.md; do cp -c "finals_pi/$f" "$stage/"; done
cp -Rc finals_pi/vendor "$stage/vendor"; cp -Rc finals_pi/model_weights/hf_cache "$stage/model_weights/hf_cache"
cp -Rc "$ck" "$stage/model_weights/policy"
for f in policy_preprocessor.json policy_postprocessor.json policy_preprocessor_step_2_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
  [ -e "$stage/model_weights/policy/$f" ] || cp -c "finals_pi/model_weights/policy_v044_orig/$f" "$stage/model_weights/policy/$f"
done
find "$stage" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null
# 絶対パスの混入検査(config/json)
if grep -lE "/Users/|/workspace/" "$stage"/model_weights/policy/*.json 2>/dev/null; then say "★ json に絶対パスが残っている"; exit 1; fi
./venv/bin/python -c "import compileall,sys; sys.exit(0 if compileall.compile_file('$stage/policy_server.py', quiet=1) else 1)" || { say "★ policy_server.py が compile できない"; exit 1; }
# 運営のバリデータ(静的検査)。finrepo の validate_submission.py
( cd ~/dev/PARC2026_final && ~/dev/PARC2026_pre/venv/bin/python validate_submission.py --static "$stage" > /tmp/validate_$tag.log 2>&1 ) && say "  静的検査 OK" || { say "★ 静的検査に失敗"; tail -8 /tmp/validate_$tag.log; exit 1; }
rm -f "$out"
( cd "$stage" && zip -r -q -X "$out" . ) || { say "★ zip 失敗"; exit 1; }
unzip -tq "$out" > /dev/null || { say "★ zip の CRC 検査に失敗"; exit 1; }
sz=$(stat -f%z "$out"); [ "$sz" -lt 20000000000 ] || { say "★ 20GB 超 ($sz)"; exit 1; }
shasum -a 256 "$out" | tee "$out.sha256"
rm -rf "$stage"
say "T3PI_ZIP_DONE $out $((sz/1000000)) MB sha $(cut -c1-16 "$out.sha256") / 重み sha $(grep -a 'checkpoint sha256' work/chain_$tag.log 2>/dev/null | tail -1 | awk '{print $3}') / 公式 $(grep -aE '★ 成功' work/eval_t3${tag}_official.log 2>/dev/null | tail -1)"
