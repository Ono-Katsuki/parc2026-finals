#!/usr/bin/env python3
"""先生 v7 の候補の旗を mini_dagger.py に足す(既定は全部 0 = 従来と同じ)。置換は 1 か所ずつ数を確かめる。"""
import sys
p = sys.argv[1]; s = open(p).read()
assert "OVG" not in s, "もう入っている"
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:60], s.count(a)); s = s.replace(a, b)
# 旗の定義(CLDESC の行の後ろ)
rep("def held_by_fingers(w, dw, opn, ww=.0388):",
    'OVG = float(os.environ.get("OVG", 0)); UPB = float(os.environ.get("UPB", 0)); NTOP = float(os.environ.get("NTOP", 0)); OVP = float(os.environ.get("OVP", 0))   # ★ 11/21 先生 v7 の候補(既定 0 = 従来と同じ)。比例の減速のしっぽ(残りの 1 割ずつ)を切る: OVG = 掴む降下の的を OVG m 下に置く(止まる高さ・閉じる条件は同じ)/ UPB = 運ぶ高さの UPB m 手前から水平を始める(上がり続けながら。従来 0.03)/ NTOP = 置き場の真上と読む水平の幅(上での値。従来 0.02。PLACE_SERVO と組で)/ OVP = 置く降下の的を OVP m 下に(開く高さは同じ)\n'
    "def held_by_fingers(w, dw, opn, ww=.0388):")
rep("    gate = 0.03   # 真上へ寄せながら降り始める水平距離", '    gate = float(os.environ.get("GATE", 0.03))   # 真上へ寄せながら降り始める水平距離(★ 11/21 GATE: 測定用。既定は従来と同じ)')
rep("else 0.02 if PLACE_HYS else PLACE_NEAR)", "else (NTOP or 0.02) if PLACE_HYS else PLACE_NEAR)")
rep("return go(np.array([e[0], e[1], ztop]), 1) if e[2] < ztop - 0.03 else go(np.array([tgt[0] + e[0] - op[0], tgt[1] + e[1] - op[1], ztop]), 1)",
    "return go(np.array([e[0], e[1], ztop]), 1) if e[2] < ztop - (UPB or 0.03) else go(np.array([tgt[0] + e[0] - op[0], tgt[1] + e[1] - op[1], ztop]), 1)")
rep("if e[2] > zp + 0.015: return go(np.array([tgt[0] + e[0] - op[0], tgt[1] + e[1] - op[1], zp]) if PLACE_SERVO else np.array([e[0], e[1], zp]), 1)",
    "if e[2] > zp + 0.015: return go(np.array([tgt[0] + e[0] - op[0], tgt[1] + e[1] - op[1], zp - OVP]) if PLACE_SERVO else np.array([e[0], e[1], zp - OVP]), 1)")
rep("        return go(ge, -1)   # 真上へ寄せながら降りる", "        return go(ge - np.array([0.0, 0.0, OVG]), -1)   # 真上へ寄せながら降りる(★ 11/21 OVG: 的だけ下へ。止まる高さは上の行のまま)")
open(p, "w").write(s); compile(s, p, "exec"); print("V7_PATCH_DONE")
