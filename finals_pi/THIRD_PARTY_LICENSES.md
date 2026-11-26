# サードパーティ・ライセンス告知（提出パッケージ同梱用テンプレート）

本パッケージには以下の第三者ソフトウェア・モデル・データに由来する成果物が含まれる。

## transformers（改変版・同梱）
- ライセンス: Apache License 2.0（全文を `vendor/transformers/LICENSE` に同梱すること）
- 改変告知: `models/llama/modeling_llama.py` に Moo Jin Kim による双方向注意修正
  （openvla-oft 用・SDPA 経路）を適用した改変版である。

## OpenVLA / OpenVLA-OFT（ベースモデル重み）
- ベース LLM は Llama 2 系: Llama 2 Community License の通知義務に従う。
- prismatic コード: MIT。

## π₀.₅（教師モデル、重みは同梱しない）
- 学習データの一部は π₀.₅（PaliGemma 系）の出力（ロールアウト軌跡）から蒸留により
  作成された。Gemma Terms of Use の Model Derivatives 条項に基づく通知:
  本モデルは Gemma の出力を用いた蒸留の成果物を含み、Gemma Prohibited Use Policy が
  引き続き適用される。

## LIBERO / LIBERO-plus（環境・データ）
- LIBERO: MIT。LIBERO-plus 公式データセット（使用した場合）: MIT（HF データセットカードの宣言による）。

---
★ zip 前に: `vendor/transformers/LICENSE`（Apache-2.0 全文）の存在を確認し、
  本ファイルをパッケージ直下に `THIRD_PARTY_LICENSES.md` として置く。
  check_package.sh が同梱を検査する。
