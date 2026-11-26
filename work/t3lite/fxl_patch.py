"""★ 11/21 測定専用: 提出の形の policy_server.py に「什器の型と点の記録の口」を足した写しを作る(後回し #4: 什器の全部重ね 5/24 の「点の先」の切り分け)。
   環境変数 T3_FLOG = 出力の頭 → <頭>.<ポート> に json を 1 本につき 2〜3 行:
     ev=type: 型の頭の出力 y(什器でない / 押す / 引く / つまんで弧, 手首 90°)・選んだ型 k・3 本目の答え ansf・指示文の頭 q(起動時の試し呼びも 1 行出る)
     ev=t0:   掴む点 pk・置く点 pl0・什器の型 fxa(型を選んでも点が読めなければ掴んで置く側へ落ちる → それを見る)
     ev=pt:   触れる点 A・向かう先 B・手首の向き yth
   環境変数なしなら元と同じ動き。この写しは zip にしない。
   第 3 引数(省ける)= 什器の点だけを答える 4 本目の Qwen の置き場(例 work/t3lite/bake_ft23k = 11/19 に視点・見た目・ノイズつきの什器の例で教え直した版)。
     提出の形(kz 系)は什器の点も型も qwen_fx(ft17k)で読む。型の頭 fxh は ft17k の隠れ状態で学習したので qwen_fx は残し、点の答えだけ 4 本目に替える(11/19 の構成 u と同じ差し込み方)。
     重みの置き場は元へのリンクの集まりに作り直し、qwen_fx2 だけ足す。
   usage: fxl_patch.py <元の提出の形の dir> <写しの dir(work/ の直下)> [什器の点の Qwen の dir]"""
import os, shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]); fx2 = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None
assert not dst.exists(), f"{dst} が既にある"
assert fx2 is None or (fx2 / "config.json").exists(), f"{fx2} に config.json が無い"
s = (src / "policy_server.py").read_text()
def ins(anchor, add, before=False):
    global s
    assert s.count(anchor) == 1, (anchor[:60], s.count(anchor))
    s = s.replace(anchor, add + anchor if before else anchor + add)
L = lambda v: f"(None if {v} is None else [float(_v) for _v in {v}])"
ins("            if self.fxa is not None: ansf = gen(txt, 60, self.qwenf)\n",
    '            self._flog({"ev": "type", "q": str(ins)[:160], "y": [float(_v) for _v in y], "k": k, "ansf": ansf})   # ★ 測定専用(fxl_patch.py)\n')
ins("            if fx is not None and pk is not None and pl0 is not None:\n",
    '            self._flog({"ev": "t0", "fxa": (None if fx is None else [int(fx[0]), fx[1]]), "pk": ' + L("pk") + ', "pl0": ' + L("pl0") + '})   # ★ 測定専用(fxl_patch.py)\n', before=True)
ins("                self.fx, self.fA, self.fB = int(fx[0]), A, B; self.yth = float(fx[1]) if fx[1] is not None else self._yaw3(A, B)\n",
    '                self._flog({"ev": "pt", "fx": self.fx, "A": [float(_v) for _v in A], "B": [float(_v) for _v in B], "yth": float(self.yth)})   # ★ 測定専用(fxl_patch.py)\n')
ins("    def _fx_act(self, o, e, hy):",
    '    def _flog(self, d):   # ★ 測定専用の口(fxl_patch.py)。環境変数 T3_FLOG が無ければ何もしない\n'
    '        import json, os, sys\n'
    '        p = os.environ.get("T3_FLOG")\n'
    '        if p:\n'
    '            pt = sys.argv[sys.argv.index("--port") + 1] if "--port" in sys.argv else "0"\n'
    '            with open(f"{p}.{pt}", "a") as f: f.write(json.dumps(d, ensure_ascii=False) + "\\n")\n\n', before=True)
if fx2 is not None:   # 什器の点だけ 4 本目に答えさせる(型は qwen_fx のまま)
    ins('        self.qwenf = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_fx"), dtype=qdt).to(dev).eval() if (D / "qwen_fx").is_dir() else None',
        '        self.qwenf2 = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_fx2"), dtype=qdt).to(dev).eval() if (D / "qwen_fx2").is_dir() else None   # ★ 測定専用(fxl_patch.py): 什器の点だけを答える 4 本目\n', before=True)
    old = "            if self.fxa is not None: ansf = gen(txt, 60, self.qwenf)\n"; assert s.count(old) == 1
    s = s.replace(old, "            if self.fxa is not None: ansf = gen(txt, 60, self.qwenf2 if self.qwenf2 is not None else self.qwenf)\n")
dst.mkdir(); (dst / "policy_server.py").write_text(s); shutil.copy(src / "requirements.txt", dst / "requirements.txt")
if fx2 is None: os.symlink(src / "model_weights", dst / "model_weights")
else:
    (dst / "model_weights").mkdir()
    for p in sorted((src / "model_weights").iterdir()): os.symlink(p.resolve(), dst / "model_weights" / p.name)
    assert not (dst / "model_weights" / "qwen_fx2").exists(); os.symlink(fx2, dst / "model_weights" / "qwen_fx2")
print("写し", dst, "行数", s.count("\n"), "口の行", s.count("_flog("), "什器の点の 4 本目", fx2)
