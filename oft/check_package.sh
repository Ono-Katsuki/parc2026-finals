#!/bin/bash
# 提出 zip を固める前の機械検査（監査 F14 で「散文の注意書きだけが防波堤」と指摘された分の機械化）。
#   使い方: bash oft/check_package.sh <パッケージのルート>
# 全項目 OK のときだけ exit 0。
set -u
PKG="${1:?パッケージのルートを指定}"
fail=0
ck () { if eval "$2"; then echo "  OK  $1"; else echo "★ NG  $1"; fail=1; fi; }

echo "=== 提出前検査: $PKG ==="
ck "fork版transformers (Moo Jin マーカー1箇所)" \
   "[ \"\$(grep -c 'Moo Jin' \"$PKG\"/vendor/transformers/models/llama/modeling_llama.py 2>/dev/null)\" = 1 ]"
ck "グリッパ後処理 (sign→反転) が policy_server にある" \
   "grep -q 'np.sign' \"$PKG\"/policy_server.py && grep -q -- '\\*= -1.0' \"$PKG\"/policy_server.py"
# ★ '/Users/' や '/home/' の一般検索は上流 transformers の変換スクリプト
#   （他人の絶対パス入り）で誤検知する。探すのは「この機のユーザー名」だけで十分
#   （ビルドパス漏れは必ず自分のユーザー名を含む）
ck "ビルドパス・ユーザー名の漏れなし" \
   "! grep -rIl --exclude='*.safetensors' -e \"$(whoami)\" \"$PKG\" | grep -q ."
ck "_name_or_path が絶対パスでない" \
   "! python3 -c \"import json,sys;c=json.load(open('$PKG/model_weights/policy/config.json'));p=str(c.get('_name_or_path',''));sys.exit(0 if p.startswith('/') else 1)\" 2>/dev/null"
ck "dataset_statistics.json 同梱" "[ -f \"$PKG\"/model_weights/policy/dataset_statistics.json ]"
ck "remote code 4点同梱" \
   "ls \"$PKG\"/model_weights/policy/configuration_prismatic.py \"$PKG\"/model_weights/policy/modeling_prismatic.py \"$PKG\"/model_weights/policy/processing_prismatic.py > /dev/null 2>&1"
ck "vendor/prismatic の diffusers が遅延 import のまま" \
   "! head -20 \"$PKG\"/vendor/prismatic/models/action_heads.py 2>/dev/null | grep -q 'from diffusers'"
ck "THIRD_PARTY_LICENSES 同梱" "ls \"$PKG\"/THIRD_PARTY_LICENSES* > /dev/null 2>&1"
# ★★ ast.parse ではなく compile() で検査する（2026-08-24 の採点失敗）。
#   `from __future__ import annotations` の位置違反は **ast.parse は通し、compile だけが落とす**。
#   公式バリデータの構文チェックも ast 系なので、これは自前で見るしかない。
ck "policy_server.py が compile() を通る" \
   "python3 -c \"compile(open('$PKG/policy_server.py').read(),'p','exec')\" 2>/dev/null"
ck "変更不可部が公式テンプレと一致" \
   "python3 -c \"
from pathlib import Path
M='# ============================================================\\n# 以下は変更不可\\n# ============================================================'
a=Path('$PKG/policy_server.py').read_text(); b=Path.home().joinpath('dev/PARC2026_final/submission_template/policy_server.py').read_text()
import sys; sys.exit(0 if (M in a and M in b and a.split(M,1)[1]==b.split(M,1)[1]) else 1)\" 2>/dev/null"

# ★★ 起動時にしか出ないバグ（2026-08-24 の2件目）: BasePolicy と MyPolicy の間の
#   補助関数を移植で落とし、ウォームアップで NameError になった。構文は正しいので
#   compile も ast も通る。**トップレベル定義が予選版と一致するか**を機械照合する。
ck "トップレベル定義が予選版と一致（補助関数の脱落検出）" \
   "python3 -c \"
import ast, sys
from pathlib import Path
def tops(p):
    t = ast.parse(Path(p).read_text()); o=set()
    for n in t.body:
        if isinstance(n,(ast.FunctionDef, ast.ClassDef)): o.add(n.name)
        elif isinstance(n, ast.Assign): o |= {x.id for x in n.targets if isinstance(x, ast.Name)}
    return o
a = tops(Path.home()/'dev/PARC2026_pre/oft/ref/prelim_policy_server.py')
b = tops('$PKG/policy_server.py')
sys.exit(0 if not (a - b) else 1)\" 2>/dev/null"

# ★ どのモデルが入っているかを毎回目視する（2026-08-24 に素のOFTを提出しかけた）
#   soup(予選提出)=114a37ae / v4(別人)=61eaf019 / 素のOFT=d225eaff
ah="$PKG/model_weights/action_head--150000_checkpoint.pt"
if [ -f "$ah" ]; then
  ahcrc=$(python3 -c "import zlib,sys;print(format(zlib.crc32(open(sys.argv[1],'rb').read())&0xffffffff,'08x'))" "$ah")
  case "$ahcrc" in
    114a37ae) echo "  OK  モデル同定 action_head=$ahcrc (soup / 予選提出と同一)" ;;
    d225eaff) echo "★ NG  モデル同定 action_head=$ahcrc (**素のOFT＝未学習**)"; fail=1 ;;
    61eaf019) echo "★ NG  モデル同定 action_head=$ahcrc (v4＝我々の提出物ではない)"; fail=1 ;;
    *)        echo "  ??  モデル同定 action_head=$ahcrc (未知。意図した重みか確認する)" ;;
  esac
else
  echo "★ NG  action_head が無い"; fail=1
fi
sz=$(du -sg "$PKG" 2>/dev/null | awk '{print $1}')
ck "サイズ ${sz:-?}GB < 20GB" "[ \"${sz:-99}\" -lt 20 ]"
echo
[ $fail = 0 ] && echo "=== 全項目 OK ===" || echo "=== ★ NG あり。固める前に直す ==="
exit $fail
