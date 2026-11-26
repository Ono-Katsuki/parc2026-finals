"""ep_labels を「何があれば解けたか」の 5 分類にまとめる(10/02)。違う場所で掴む・迷走は、見た目を変えるカテゴリ(照明・視点・ノイズ・背景)なら「見え」、
それ以外(開始姿勢・配置・言い換え)なら「言葉(対象の選択)」/「迷い」に振る。"""
import json
from collections import Counter
L = json.load(open("work/analysis_1002/ep_labels.json"))
VIS = {"Light Conditions", "Camera Viewpoints", "Sensor Noise", "Background Textures"}
T2 = {"Camera Viewpoints", "Objects Layout", "Robot Initial States", "Sensor Noise"}
def big(e):
    lab = e["lab"]
    if lab.startswith("構造"): return "構造(誰も解けない)"
    if lab.startswith("器用さ"): return "器用さ"
    if lab == "対象: 別の物を運んだ": return "言葉(取り違え)"
    if lab == "対象: 違う場所で掴む": return "見え" if e["cat"] in VIS else "言葉(取り違え)"
    if lab == "迷い: 掴みに行かず迷走": return "見え" if e["cat"] in VIS else "迷い"
    return "迷い"
ORDER = ["器用さ", "構造(誰も解けない)", "見え", "言葉(取り違え)", "迷い"]
for who in ["R1", "pi"]:
    X = [e for e in L if e["who"] == who]; F = [e for e in X if not e["succ"]]
    for name, S in [("全カテゴリ", F), ("T2 の 4 カテゴリ", [e for e in F if e["cat"] in T2])]:
        c = Counter(big(e) for e in S); n_eps = len([e for e in X if (name == "全カテゴリ" or e["cat"] in T2)])
        print(f"{who:3s} {name:10s} 失敗 {len(S):5d}(全 {n_eps} 本の {100*len(S)/n_eps:.1f}%): " +
              "  ".join(f"{k} {c[k]}({100*c[k]/len(S):.0f}%)" for k in ORDER))
    cc = Counter((e["cat"][:8], big(e)) for e in F)
    print("     カテゴリ別:", " | ".join(f"{cat}: " + " ".join(f"{k[:2]}{cc[(cat, k)]}" for k in ORDER if cc[(cat, k)]) for cat in sorted({e['cat'][:8] for e in F})))
