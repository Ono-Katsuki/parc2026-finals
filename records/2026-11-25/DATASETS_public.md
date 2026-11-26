# フォルダ別の説明

アップロード中のため、まだ置かれていないフォルダがあります。「公開」欄の ○ は全ファイル、一部 は一部のファイルだけを置いているものです。件数と大きさは取り込み元の数です。

LIBERO / LIBERO-plus のシミュレータで集めた操作の記録(npz)のフォルダ別の説明です。ライセンスは [LICENSE.md](LICENSE.md) の区分を各行に書いています。

## 読み方
- 件数と大きさは、取り込み元の一覧から 2026-11-25 に数えた npz の値です(1 個 3.5 GB 以上のファイルは含めていません)。
- RIS = LIBERO-plus の Robot Initial States。
- 逆向き課題 = 順方向の課題の終わりから始め、物を取り出して元の机や別の場所へ置く課題(`meta.category` では Track3 Reversal)。スクリプト教師 = シミュレータの真の位置を使って動くプログラム。
- 「成功のみ」は収集時の判定(課題の述語が成立し、対象外の物の移動が 1 mm 以内)による成功だけを保存したもの。反転系の判定には不具合のあったものがあるので注記を見てください。

## 共通の形
| 項目 | 内容 |
|---|---|
| `front_<i>` / `wrist_<i>` | エピソード i の正面・手首の画像(JPEG)。圧縮列(uint8 の 1 次元)で、コマごとに区切りがあります。画像はシミュレータの生の向き(上下左右の反転前) |
| `state_<i>` | (T, 9)。手先位置 3・四元数 xyzw 4・グリッパ 2 |
| `action_<i>` | (T, 7)。[-1, 1] の手先差分 6 とグリッパ(-1 開・+1 閉) |
| `initstate_<i>` | 人手デモ系だけ。シミュレータの初期状態 |
| `meta` | JSON 文字列。task_id・category・instruction・`episodes[]`(seed・success・collided・steps など)。プールによって `success` が無いものがあり、その場合は成功だけの保存です |
| 例外 | `pool_dagger` は `taction_<i>`(ラベル付け直した行動)・`tidx_<i>`(時刻)・`tstate_<i>`。`t3lite/` は別の形(下) |

## 直下のフォルダ
| フォルダ | 件数 / 大きさ | 公開 | 内容 | 動かしたもの | 対象 | 成否 | 注意 | ライセンス |
|---|---|---|---|---|---|---|---|---|
| `pool_mac_t12` | 1,357 個 / 3.98 GB | ○ | 学習用のロールアウト。1 タスク 4 本(1,357 ファイル = 5,428 エピソード、成功 3,840・衝突 1,014) | OpenVLA-OFT に π0.5 のロールアウトで LoRA 追加学習した方策(27,000 step) | LIBERO-plus の 7 カテゴリ | 成功・失敗 | 300 step 上限。同じファイル名で中身が違うものが `pool_mac_t12_rb` にある | OFT 由来 |
| `pool_mac_t12_rb` | 1,553 個 / 4.63 GB | ○ | 同上の別収集(1,553 ファイル = 6,212 エピソード、成功 4,145・衝突 1,169) | 同上 | LIBERO-plus 6 カテゴリ(Language を除く) | 成功・失敗 | 上と同名のファイルを同一視しないこと | OFT 由来 |
| `pool_teacher_sft` | 4,220 個 / 3.18 GB | ○ | 上の 2 プールの失敗(衝突・時間切れなど)の途中の状態から、スクリプト教師が引き継いで課題を終えたデモ。1 ファイル 1 エピソード | 始点の状態 = 追加学習した OpenVLA-OFT が通った状態(`t0` step 目)。保存された行動 = スクリプト教師(人手デモの区間を物の座標に合わせて追う) | LIBERO-plus の 7 カテゴリ | 成功のみ(4,220 本、すべて非衝突) | `meta.src` = 引き継ぎ元、`meta.back` = 引き継ぎ点、`meta.phases` = 段の結果、`meta.r1` = 元の失敗の種類。画像だけの方策には再現しにくい数 mm の隙間の場面を含む | OFT 由来+人手デモ由来+スクリプト |
| `sft_eval` | 976 個 / 2.80 GB | ○ | π0.5 の教師付き追加学習 18 条件の評価ロールアウト(976 ファイル・4,064 エピソード)。`lr*`・`bnd*`・`fix*`・`opt*` = 学習率や学習面・サンプルの取り方、`exw*` = 損失の配分、`light300` = 300 タスク、`confirm8` = 1 タスク 8 本。`f16_all_1000` は OpenVLA-OFT のロールアウトを教師に学習した版 | π0.5(追加学習後) | LIBERO-plus(主に RIS・Light) | 成功・失敗 | 条件間で同じ 40 タスクを使う。seed 42〜 | π 由来(f16 は OFT 由来のデータも使った学習) |
| `runs_rp` | 2,730 個 / 8.29 GB | ○ | OpenVLA-OFT 系の追加学習の各 step の評価(`results/eval_<学習>_<step>_<評価セット>`、2,600 ファイル、および `results_t3oft/` の平均化モデル 130 ファイル)。`bal0` は学習前の重み。評価セット t2 = 40 タスク(RIS・Camera・Noise・Objects 各 10)、t1r = 90 タスク(背景 70・照明 20)。1 タスク 4 本 | OpenVLA-OFT(追加学習後・ほか学習前・2 モデルの重み平均) | LIBERO-plus | 成功・失敗 | 学習の名前は作者の条件名(f5rep・bal・t1bal・risonly・f5x・soupa1 など) | OFT 由来 |

## `pools/`
| フォルダ(`pools/` の下) | 件数 / 大きさ | 公開 | 内容 | 動かしたもの | 対象 | 成否 | 注意 | ライセンス |
|---|---|---|---|---|---|---|---|---|
| `pool_pi05` | 2,518 個 / 6.98 GB | ○ | LIBERO-plus のロールアウト。seed 42〜45、1 タスク 4 本 | π0.5(lerobot/pi05_libero_finetuned_v044) | LIBERO-plus: Robot Initial States・Light Conditions | 成功・失敗 | 10 step ごとに再推論(タスク完了まで)。評価セットと重なる 29 ファイルは `_unused/` へ移してある | π 由来 |
| `pool_oft` | 743 個 / 2.71 GB | ○ | LIBERO-plus のロールアウト。seed 42〜45、1 タスク 4 本 | OpenVLA-OFT(Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata) | LIBERO-plus: Camera・Sensor Noise・Language・RIS・Light・Background | 成功・失敗 | 8 step ごとに再推論。収集条件は meta に無い(収集は 2026-08-22〜24) | OFT 由来 |
| `pool_dagger` | 782 個 / 2.84 GB | ○ | pool_oft の各エピソードの 8 step ごとの観測に、π0.5 の行動チャンクを付け直したもの | 訪問 = OpenVLA-OFT、ラベル = π0.5 | LIBERO-plus(pool_oft と同じ) | 成功・失敗(失敗した状態も使う) | 行動は taction_i、位置は tidx_i、状態は tstate_i(action_i は無い)。これを使った追加学習で成功率が下がった記録がある | OFT 由来+π 由来 |
| `pool_extra` | 40 個 / 0.12 GB | ○ | 追加学習した π0.5 の評価記録から、40 タスクを各 1 ファイル選んだもの(成功本数が多い→成功時の jerk が小さい順) | π0.5(追加学習後) | LIBERO-plus: 主に RIS | 成功・失敗 | 選抜済みなので成功率の推定には使えない | π 由来 |
| `parc2026-box/pools` | 85 個 / 0.20 GB | ○ | 行動倍率 1.25 で動かした自己ロールアウトから、成功・非衝突・時間切れなし・jerk 下位 75% を選んだもの(data_f5fast) | 追加学習した OpenVLA-OFT | LIBERO-plus: Objects Layout ほか | 成功のみ | これで追加学習すると衝突が増えた記録がある | OFT 由来 |
| `pool_human` | 80 個 / 8.2 MB | ○ | LIBERO 人手デモの行動列と初期状態(画像なし) | 人手デモ | LIBERO-90 | 成功のみ | 画像は含まない。LIBERO 公開データセットの値の取り出し | CC BY 4.0(人手デモ由来) |
| `pool_human10` | 1 個 / 0.2 MB | ○ | 同上 | 人手デモ | LIBERO-10(1 タスク 50 本) | 成功のみ | pool_human_libero_10 と重なる課題 | CC BY 4.0(人手デモ由来) |
| `pool_human_bak20` | 10 個 / 0.7 MB | ○ | 同上(1 タスク 20 本の旧版) | 人手デモ | LIBERO-90 | 成功のみ | 50 本版に取り直す前の控え | CC BY 4.0(人手デモ由来) |
| `pool_human_goal` | 10 個 / 1.4 MB | ○ | 同上 | 人手デモ | LIBERO-Goal(各 50 本) | 成功のみ | — | CC BY 4.0(人手デモ由来) |
| `pool_human_object` | 10 個 / 1.6 MB | ○ | 同上 | 人手デモ | LIBERO-Object(各 50 本) | 成功のみ | — | CC BY 4.0(人手デモ由来) |
| `pool_human_spatial` | 10 個 / 1.5 MB | ○ | 同上 | 人手デモ | LIBERO-Spatial(各 50 本) | 成功のみ | — | CC BY 4.0(人手デモ由来) |
| `pool_human_libero_10` | 8 個 / 1.8 MB | ○ | 同上 | 人手デモ | LIBERO-10(各 50 本) | 成功のみ | — | CC BY 4.0(人手デモ由来) |
| `pool_human_flat` | 25 個 / 0.62 GB | ○ | pool_human_replay を画像の圧縮列(uint8)形式へ直したもの | 人手デモの再生 | LIBERO-90(25 課題) | 成功のみ | 内容は pool_human_replay と同じ 1,153 本 | CC BY 4.0(人手デモ由来) |
| `pool_humanrev_flat` | 20 個 / 0.34 GB | ○ | pool_humanrev を圧縮列形式へ直したもの | 同上 | 逆向き課題 | 成功のみ | 同上 | CC BY 4.0(人手デモ由来) |
| `data_t3oft_synth` | 72 個 / 3.99 GB | ○ | 逆向き 47 課題と順方向の人手デモ 25 課題から、短い順に選んだ学習用の束 | スクリプト教師+人手デモの再生 | 逆向き課題+LIBERO-90 順方向 | 成功のみ | 選抜(短い順)のため歩留まりの推定には使えない。Human Demo の meta.scale は選抜時の札で、実際の再生倍率とは限らない | スクリプト+人手デモ由来 |
| `pool_t3` | 364 個 / 0.24 GB | ○ | 逆向き課題を位置の真値で解いたデモ(初期の版) | スクリプト教師 | 逆向き課題 | 成功のみ | 手首の回転指令が飽和(最大 12.9σ)し、学習を壊した記録がある | スクリプト |
| `pool_t3_v3` | 9 個 / 10.6 MB | ○ | 同上 | スクリプト教師 | 逆向き課題 | 成功のみ | 同系。途中経過の版(9 ファイル) | スクリプト |
| `pool_t3_v5` | 302 個 / 0.72 GB | ○ | 同上(把持の型を 4 つまでに絞った版) | スクリプト教師 | 逆向き課題 | 成功のみ | 1 課題あたりの本数が偏る | スクリプト |
| `pool_t3_v6` | 315 個 / 0.93 GB | ○ | 同上 | スクリプト教師 | 逆向き課題 | 成功のみ | 版の違いの記録なし | スクリプト |
| `pool_t3_yaw0` | 58 個 / 66.3 MB | ○ | 回転の要らない把持(yaw≒0)だけに絞った版 | スクリプト教師 | 逆向き課題 | 成功のみ | 歩留まり 16〜18% | スクリプト |
| `pool_t3_frypan` | 6 個 / 31.4 MB | ○ | フライパンを棚から机へ下ろすデモ(縁から落として拾い直す) | スクリプト教師 | 逆向き課題 | 成功のみ | 長さ 399〜473 step で 300 step を超える | スクリプト |
| `pool_t3_rev_flat` | 539 個 / 0.83 GB | ○ | pool_t3_rev を圧縮列形式へ直したもの | 同上 | 逆向き課題 | 反転が成立した本(meta では success=true) | 同上。success は達成を意味しない | π 由来 |

### `pools/pool_rp/`(GPU 計算機での収集)
| フォルダ | 件数 / 大きさ | 公開 | 内容 | 動かしたもの | 対象 | 成否 | 注意 | ライセンス |
|---|---|---|---|---|---|---|---|---|
| `pool_rp/pool_rp_pi_objects` | 314 個 / 0.96 GB | ○ | 方策サーバ(メッセージ通信)で集めたロールアウト。1 タスク 4 本 | π0.5 | Objects Layout | 成功・失敗 | 成功 868/1,264(記録) | π 由来 |
| `pool_rp/pool_rp_oft_objects` | 337 個 / 1.17 GB | ○ | 同上 | OpenVLA-OFT | Objects Layout | 成功・失敗 | 成功 770/1,360(記録) | OFT 由来 |
| `pool_rp/pool_rp_oft_camera` | 346 個 / 1.07 GB | ○ | 同上 | OpenVLA-OFT | Camera Viewpoints | 成功・失敗 | 成功 936/1,400(記録) | OFT 由来 |
| `pool_rp/pool_rp_oft_noise` | 161 個 / 0.48 GB | ○ | 同上 | OpenVLA-OFT | Sensor Noise | 成功・失敗 | 動きぶれの変種は収集器の不備で抜けている | OFT 由来 |
| `pool_rp/pool_rp_pi_noise` | 71 個 / 0.26 GB | ○ | 同上 | π0.5 | Sensor Noise | 成功・失敗 | 同上 | π 由来 |
| `pool_rp/pool_kick_camera` | 493 個 / 2.04 GB | ○ | 開始姿勢を乱し途中で押して復帰させるロールアウト | π0.5 | Camera Viewpoints | 成功・失敗 | 途中で外から加えた行動を含む(kick_steps に記録) | π 由来 |
| `pool_rp/pool_kick_noise` | 484 個 / 1.80 GB | ○ | 同上 | π0.5 | Sensor Noise | 成功・失敗 | 同上 | π 由来 |
| `pool_rp/pool_kick_objects` | 410 個 / 1.46 GB | ○ | 同上 | π0.5 | Objects Layout | 成功・失敗 | 同上 | π 由来 |
| `pool_rp/pool_kick_ris` | 393 個 / 1.58 GB | ○ | 同上 | π0.5 | Robot Initial States | 成功・失敗 | 同上 | π 由来 |
| `pool_rp/pool_kick_background` | 384 個 / 1.41 GB | ○ | 同上 | π0.5 | Background Textures | 成功・失敗 | 同上 | π 由来 |
| `pool_rp/pool_kick_light` | 195 個 / 0.54 GB | ○ | 同上 | π0.5 | Light Conditions | 成功・失敗 | 同上 | π 由来 |
| `pool_rp/pool_self_oft` | 357 個 / 1.09 GB | ○ | 追加学習した方策のロールアウト | OpenVLA-OFT(追加学習後) | LIBERO-plus | 成功・失敗 | — | OFT 由来 |

### `pools/_unused/`(不採用)
| フォルダ | 件数 / 大きさ | 公開 | 内容と外した理由 | 動かしたもの | 対象 | 成否 | 注意 | ライセンス |
|---|---|---|---|---|---|---|---|---|
| `_unused/defective/ol_moved_prefix/pool_oft` | 36 個 / 0.14 GB | ○ | 物体移動型(Objects Layout)で、初期状態の登録不備の時期に集めた分。画像で別配置と確定 | OpenVLA-OFT | LIBERO-plus | 成功・失敗 | 配置が札と違う | OFT 由来 |

`_unused/duplicate`(取り込み元で他のフォルダと同一だった写し)は含めていません。

## `results/`(評価のロールアウトと逆向き課題のデモ)
元のフォルダは `results/`(その下に `pod1007/`・`pod1009/`)と `t3pools/`。

### `results/results/eval_<モデル>_<評価セット>`
いずれも OpenVLA-OFT 系の方策(追加学習した LoRA の焼き込み)。1 タスクは 4 本(`l90b` は 2 本)、seed 200〜、300 step 上限、成功・失敗とも保存、公開 = ○、ライセンス = OFT 由来。

| モデル名 | 内容 |
|---|---|
| `r1 / r1base / r1sub` | π0.5 のロールアウト(RIS・Light 主体)で OpenVLA-OFT に LoRA 追加学習した 27,000 step の重み |
| `r2t1c_cN / r2t2c_cN` | カテゴリを絞った配合で学習した重みの N step(cN の無いものは最終) |
| `r2tsft[_c9000]` | スクリプト教師の手直しデモで r1 を追加学習(9,000 step / 最終) |
| `r2tsel・r2tsel2・r2t1sel(_9k/18k/18000)` | 上のデモから大づかみな失敗の分・RIS 中心などに選んだもので追加学習 |
| `r2tmargin` | 掴みに余裕を持たせた教師デモを足した追加学習 |
| `r2dpo_c3000` | DPO による追加学習(step 3,000) |
| `r2t3f` | 逆向き課題のデモ 75% と順方向 25% で追加学習 |
| `m03・m05` | r1 に r2t1sel の差分を 0.3・0.5 倍で加えた重み |
| `s1318・sx` | 同じ学習の 2 step の平均・2 学習の平均 |
| `l90_18000` | LIBERO-90 の人手デモ再生を足した学習の 18,000 step |

| 評価セット | タスク数 | 内容 |
|---|---|---|
| t2 | 40 | LIBERO-plus RIS・Camera・Sensor Noise・Objects Layout 各 10 |
| t1r | 90 | LIBERO-plus 背景 70・照明 20 |
| t2b | 40(1 タスク欠ける回あり = 39) | 40 基タスク × 1 変種 |
| t2col | 70 | LIBERO-plus の別タスク(t2 と別 id)。内訳は `meta.category` |
| t2colB | 70 | t2col とも別 id の LIBERO-plus 70 タスク |
| l90b | 111〜112 | LIBERO-90 の摂動版(照明・物体配置ほか) |
| l90bT1 | 31 | l90b のうち 31 タスク |

| 評価フォルダ(`results/` の下) | 件数 / 大きさ |
|---|---|
| `results/eval_r1_t2_1008` | 40 個 / 0.13 GB |
| `results/eval_r1_t2b_1009` | 39 個 / 0.12 GB |
| `results/eval_r1_t2colB_1008` | 70 個 / 0.19 GB |
| `results/eval_r1sub_l90b` | 111 個 / 0.27 GB |
| `results/eval_r1sub_t1r` | 90 個 / 0.26 GB |
| `results/eval_r1sub_t2` | 40 個 / 0.13 GB |
| `results/eval_r1sub_t2col` | 70 個 / 0.21 GB |
| `results/eval_r1sub_t2colB` | 70 個 / 0.19 GB |
| `results/eval_r2dpo_c3000_t2` | 40 個 / 0.15 GB |
| `results/eval_r2t1c_c13500_t1r` | 90 個 / 0.27 GB |
| `results/eval_r2t1c_c18000_t1r` | 90 個 / 0.27 GB |
| `results/eval_r2t1c_c22500_t1r` | 90 個 / 0.25 GB |
| `results/eval_r2t1c_c27000_t1r` | 90 個 / 0.26 GB |
| `results/eval_r2t1c_c4500_t1r` | 90 個 / 0.26 GB |
| `results/eval_r2t1c_c9000_t1r` | 90 個 / 0.27 GB |
| `results/eval_r2t1sel18k_t2` | 40 個 / 0.13 GB |
| `results/eval_r2t1sel18k_t2b` | 39 個 / 0.12 GB |
| `results/eval_r2t1sel18k_t2colB` | 70 個 / 0.19 GB |
| `results/eval_r2t2c_c13500_t2` | 40 個 / 0.13 GB |
| `results/eval_r2t2c_c18000_t2` | 40 個 / 0.13 GB |
| `results/eval_r2t2c_c22500_t2` | 40 個 / 0.13 GB |
| `results/eval_r2t2c_c27000_t2` | 40 個 / 0.13 GB |
| `results/eval_r2t2c_c4500_t2` | 40 個 / 0.14 GB |
| `results/eval_r2t2c_c9000_t2` | 40 個 / 0.13 GB |
| `results/eval_r2t2c_l90b` | 112 個 / 0.26 GB |
| `results/eval_r2t2c_t1r` | 90 個 / 0.26 GB |
| `results/eval_r2t2c_t2` | 40 個 / 0.13 GB |
| `results/eval_r2t3f_t1r` | 90 個 / 0.38 GB |
| `results/eval_r2t3f_t2` | 40 個 / 0.18 GB |
| `results/eval_r2tmargin_t2` | 40 個 / 0.13 GB |
| `results/eval_r2tmargin_t2colB` | 70 個 / 0.19 GB |
| `results/eval_r2tsel18k_t2colB` | 70 個 / 0.19 GB |
| `results/eval_r2tsel2_t2` | 40 個 / 0.13 GB |
| `results/eval_r2tsel2_t2colB` | 70 個 / 0.19 GB |
| `results/eval_r2tsel9k_t2colB` | 70 個 / 0.19 GB |
| `results/eval_r2tsel_c9000_t2col` | 70 個 / 0.20 GB |
| `results/eval_r2tsft_c9000_t1r` | 90 個 / 0.27 GB |
| `results/eval_r2tsft_c9000_t2` | 40 個 / 0.13 GB |
| `results/eval_r2tsft_c9000_t2col` | 70 個 / 0.22 GB |
| `results/eval_r2tsft_l90b` | 112 個 / 0.27 GB |
| `results/eval_r2tsft_t1r` | 90 個 / 0.26 GB |
| `results/eval_r2tsft_t2` | 40 個 / 0.13 GB |
| `results/eval_r2tsft_t2col` | 70 個 / 0.22 GB |
| `results/pod1007/eval_r1_t1r` | 90 個 / 0.26 GB |
| `results/pod1007/eval_r1_t2colB` | 70 個 / 0.19 GB |
| `results/pod1007/eval_r1base_t2` | 40 個 / 0.13 GB |
| `results/pod1007/eval_r2t1sel_18k_t1r` | 90 個 / 0.27 GB |
| `results/pod1007/eval_r2tsel2_18k_t1r` | 90 個 / 0.26 GB |
| `results/pod1007/eval_r2tsel2_18k_t2` | 40 個 / 0.13 GB |
| `results/pod1007/eval_r2tsel2_18k_t2colB` | 70 個 / 0.19 GB |
| `results/pod1007/eval_r2tsel2_9k_t1r` | 90 個 / 0.27 GB |
| `results/pod1007/eval_r2tsel2_9k_t2colB` | 70 個 / 0.19 GB |
| `results/pod1009/eval_l90_18000_l90bT1` | 31 個 / 0.13 GB |
| `results/pod1009/eval_l90_18000_t1r` | 90 個 / 0.26 GB |
| `results/pod1009/eval_m03_t2` | 40 個 / 0.13 GB |
| `results/pod1009/eval_m03_t2b` | 39 個 / 0.12 GB |
| `results/pod1009/eval_m03_t2colB` | 70 個 / 0.18 GB |
| `results/pod1009/eval_m05_t2` | 40 個 / 0.13 GB |
| `results/pod1009/eval_m05_t2b` | 39 個 / 0.12 GB |
| `results/pod1009/eval_m05_t2colB` | 70 個 / 0.19 GB |
| `results/pod1009/eval_r1_l90bT1` | 31 個 / 0.15 GB |
| `results/pod1009/eval_r1_t1r` | 90 個 / 0.26 GB |
| `results/pod1009/eval_r1_t2` | 40 個 / 0.13 GB |
| `results/pod1009/eval_r1_t2b` | 39 個 / 0.12 GB |
| `results/pod1009/eval_r1_t2colB` | 70 個 / 0.19 GB |
| `results/pod1009/eval_r2t1sel_t2` | 40 個 / 0.13 GB |
| `results/pod1009/eval_r2t1sel_t2b` | 39 個 / 0.12 GB |
| `results/pod1009/eval_r2t1sel_t2colB` | 70 個 / 0.18 GB |
| `results/pod1009/eval_s1318_t2` | 40 個 / 0.12 GB |
| `results/pod1009/eval_s1318_t2b` | 39 個 / 0.12 GB |
| `results/pod1009/eval_s1318_t2colB` | 70 個 / 0.19 GB |
| `results/pod1009/eval_sx_t2` | 40 個 / 0.13 GB |
| `results/pod1009/eval_sx_t2b` | 39 個 / 0.12 GB |
| `results/pod1009/eval_sx_t2colB` | 70 個 / 0.19 GB |

### `results/t3pools/`
逆向き課題を、LIBERO-90 の場面の組み合わせ(場面 × 技能)から作った多数の課題で解いたデモ。スクリプト教師(人手デモの掴み・置きの区間を借りる)で、1 ファイル 1 本、成功のみ、公開 = ○。見た目の変種(照明・背景・カメラ・ノイズ)を `meta.vis` に記録。課題の種類は `task_id` の頭(A = 元に戻す・D = 役割の入れ替え・E = 別の什器)。ライセンス = スクリプト+人手デモ由来。

| フォルダ | 件数 / 大きさ | 収集 |
|---|---|---|
| `pool_t3g1101_d6a` | 116 個 / 0.10 GB | 課題ごとに初期状態 12 個を新しく引く深さの回(1 本目) |
| `pool_t3g1101_d6b` | 1,275 個 / 1.13 GB | 同(残りの初期状態) |
| `pool_t3g1101_d7ma` | 16 個 / 16.5 MB | 同、本数の足りない課題(1 本目) |
| `pool_t3g1101_d7mb` | 219 個 / 0.22 GB | 同(残り) |
| `pool_t3g1101_d8a` | 3 個 / 4.0 MB | 課題ごとの本数を決めた 2 周目(1 本目) |
| `pool_t3g1101_d8b` | 66 個 / 66.9 MB | 同(残り) |
| `pool_t3g1101_dz1a` | 13 個 / 8.2 MB | デモが 0 本だった課題を直線的に動く教師で解いた回(1 本目) |
| `pool_t3g1101_dz1b` | 33 個 / 20.6 MB | 同(残り) |
| `pool_t3g1101_dz2a` | 12 個 / 7.9 MB | dz1 で解けた課題に初期状態 12 個を足した回(1 本目) |
| `pool_t3g1101_dz2b` | 163 個 / 0.11 GB | 同(残り) |
| `pool_t3g1102_m1` | 94 個 / 91.3 MB | 記録なし(追加の収集) |
| `pool_t3g1102_m2` | 28 個 / 28.4 MB | 記録なし(追加の収集) |

`results/runs/` に npz はありません。

## `t3lite/`(小型モデルの学習に使った観測と特徴)
観測は、シミュレータの真の位置から作るスクリプト教師が逆向き課題を解く(わざと位置を外す試行を含む)ときの、正面・手首の画面と、物と置き場所の真の相対位置。方策のロールアウトではありません。形: `f`・`w` = 正面・手首の JPEG 列、`s` = 手先などの状態、`p` = 見当の位置、`y` = 真の相対位置、`l`・`lift`・`ok` = 段・持ち上げ・成否、`th`・`oyaw` = 指の向き・物の向き。成否は `ok`(1/0)で、成功も失敗も含みます。ライセンス = スクリプト(初期状態を人手デモの終わりから作るものは CC BY 4.0 の人手デモ由来も該当)。

| フォルダ(`t3lite/data/t3lite_refd/` の下) | 件数 / 大きさ | 公開 | 内容 |
|---|---|---|---|

| 特徴ファイル(同じ階層) | 大きさ | 内容 |
|---|---|---|
| `dino_cada.npz` | 1.25 GB | DINOv2-small のパッチ特徴(正面 `F`・手首 `W`)を PCA で 32 次元にしたもの。`Y` = 真の相対位置、`T`・`E` = 課題・エピソード、`P`・`mu` = 射影と平均 |
| `dino_cadc.npz` | 1.11 GB | DINOv2-small のパッチ特徴(正面 `F`・手首 `W`)を PCA で 32 次元にしたもの。`Y` = 真の相対位置、`T`・`E` = 課題・エピソード、`P`・`mu` = 射影と平均 |
| `dino_v1.npz` | 1.62 GB | DINOv2-small のパッチ特徴(正面 `F`・手首 `W`)を PCA で 32 次元にしたもの。`Y` = 真の相対位置、`T`・`E` = 課題・エピソード、`P`・`mu` = 射影と平均 |
| `pool_pick.npz` | 1.64 GB | 既存のデモプールの手首画像の近距離特徴(作り方の細部は記録なし。材料の方策は混在するので、OFT 由来・π 由来の両方の条件があるものとして扱う) |

`t3lite/results/` は 430 個 / 1.21 GB。`results/results/` の同名フォルダと全ファイルのパスと大きさが一致する写しです(OFT 由来)。

## ライセンスの注意
- 人手デモ由来のものは LIBERO(Liu et al., 2023、CC BY 4.0)の表示が必要です。`pool_human*` は LIBERO の公開データセットの行動列と初期状態を取り出して形だけ変えたものです。
- スクリプト教師の一部も、人手デモの回転・大きさ・掴みの区間を借りているため「スクリプト+人手デモ由来」としています。
- OFT 由来・π 由来の条件は LICENSE.md を見てください。1 ファイルに複数の出所が混ざるものは、該当するすべてに従ってください。
