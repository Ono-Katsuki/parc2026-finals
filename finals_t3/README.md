# finals_t3 — Track3 専用ポリシーサーバー（π系）

**finals_pi から分離した Track3 提出用パッケージ。** T1/T2（OFT soup 系）とは
設定を共有しない。予選で AUTOFIX が既定 OFF のまま提出物内で死んでいた事故の
再発防止として、**必要なフラグはコード既定で ON に焼き込む**。

## finals_pi との差分（これだけ）
| 項目 | finals_pi | finals_t3 |
|---|---|---|
| IMG_FIX（カメラ配線修正） | 環境変数 PARC_IMGFIX=1 が必要 | **既定 ON** |
| GRIP_SNAP（グリッパ±1二値化） | 既定 OFF | 既定 OFF（**対応100epで有害と実測**: 成功2→0・近接6件全悪化。躊躇は腕側だった） |

## model_weights
未同梱。T3 モデル確定後（vislora / GRIP_SNAP 評価の結果で選定）に
`model_weights/policy` として配置する。候補: work/sft_t3_v4/checkpoint。

## 梱包時の検査（毎回）
1. `python -c "compile(open('policy_server.py').read(),'','exec')"`（ast.parse でなく compile）
2. config.json の `_name_or_path` 等のビルドパス潰し
3. zip 後にハッシュ照合（DL し直して往復）
