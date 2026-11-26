# Runpod で T2 教師ロールアウトを集める手順(`oft_gpu/runpod_collect.sh`)

目的: Runpod の GPU Pod に π₀.₅(公開 `lerobot/pi05_libero_finetuned_v044`)と OpenVLA-OFT(公開
`Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata`)の policy_server を立て、LIBERO-plus の
Objects Layout / Camera Viewpoints / Sensor Noise でロールアウトを集め、npz プールを HF 私設 dataset
`katsukiono/parc2026-box` の `data/` に退避する。Mac の π サーバ・sim 収集(T3)は止めずに済む。

| カテゴリ | 教師 | 目標(成功 ∧ 非衝突 ∧ 非時間切れ) | プール名 |
|---|---|---|---|
| Objects Layout | OFT / π₀.₅ | 各 750 | `pool_rp_oft_objects` / `pool_rp_pi_objects` |
| Camera Viewpoints | OFT | 700 | `pool_rp_oft_camera` |
| Sensor Noise | OFT / π₀.₅ | 各 400 | `pool_rp_oft_noise` / `pool_rp_pi_noise` |

物差し(`work/evalcfg/t2_tasks.txt` 40 / `t1_ruler_tasks.txt` / `work/eval7/*.csv`)と同じ task_id は使わない。
既存 `pool_oft`(Camera 290 / Sensor 108 タスク)と `pool_t2boost`(Sensor 98)の task_id は id 一致で除外
(`work/evalcfg/rp_exclude_pool_*.txt`。Mac で生成して kit に同梱)。選抜(jerk 層化・重複除去・時間切れ)は
収集時にはせず `make_mix.py --leg bal` に任せる。プール名は `make_mix.py` の `SOURCE_GROUP` に登録済み
(OFT 産 stride 8 / π 産 stride 10)。

## 0. Mac 側の準備(1 回)

```bash
cd ~/dev/PARC2026_pre
bash oft_gpu/pack_payload.sh kit        # kit.tar.zst を作り直して HF の code/kit.tar.zst に上げる(6MB)
```
`code/libero_code.tar.zst` と `assets/libero_assets.tar.zst`(9.4GB)は箱で使ったものがそのまま HF にある。
HF のトークンは Mac の `huggingface_hub` が既に持っている(スクリプトは値に触らない)。

## 1. Pod を作る(ユーザー確認のうえで。ここから課金)

| 項目 | 値 | 根拠 |
|---|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition(96GB) | 確認済み。X ドル/h |
| イメージ | `runpod/pytorch:1.1.0-cu1300-torch291-ubuntu2404` | Docker Hub の `runpod/pytorch` で **rc でも cluster でもない最新の cu1300 タグ**(2026-08-19、9/5 確認)。Console の「Runpod Pytorch」テンプレート一覧で cu130 の非クラスタ版が見つからなければ、テンプレートでなく **Custom → このイメージ名**で作る。torch は venv に自前で入れる(2.11.0 cu130)ので、イメージ側の torch 版は使わない |
| CUDA | `--min-cuda-version 13.0` / Console の CUDA フィルタで 13.0 | ドライバは**ホスト側**。cu130 の wheel はドライバ ≥ 580 が要る |
| Container Disk | 30 GB | OS + apt。揮発(stop で消える) |
| Volume Disk(`/workspace`) | **200 GB** | venv 2 本 12 + LIBERO 10 + OFT 15 + π 7 + プール 20〜30 + tar 一時 10 + HF cache。stop→start で残る(terminate で消える) |
| Ports | `22/tcp`(SSH)。Jupyter を使うなら `8888/http` も | サーバは 127.0.0.1 にしか bind しない(外に出さない) |
| 環境変数 | `HF_TOKEN` を Runpod の **Secrets** に置き、テンプレート/Pod の環境変数で `{{ RUNPOD_SECRET_HF_TOKEN }}` として渡す(値はここに書かない) | 私設リポの取得と退避に必要。**Pod の環境変数は PID 1 にだけ入り SSH シェルには入らない**(下の 2.) |
| SSH 鍵 | Pod 作成**前**に Runpod アカウントに登録しておく | 起動時に注入される。後から足すと再起動が要る |

runpodctl で作るなら(値を確認してから):
```bash
runpodctl pod create --name parc-collect \
  --image runpod/pytorch:1.1.0-cu1300-torch291-ubuntu2404 \
  --gpu-id "NVIDIA RTX PRO 6000 Blackwell Server Edition" --min-cuda-version 13.0 \
  --container-disk-in-gb 30 --volume-in-gb 200 --volume-mount-path /workspace \
  --ports "22/tcp" --ssh \
  --env '{"HF_TOKEN":"{{ RUNPOD_SECRET_HF_TOKEN }}"}' \
  --stop-after <ISO8601: 今+10h>        # 保険。stop はボリューム課金が残る。確実に止めるなら --terminate-after
```
Network Volume は使わない(DC に縛られて GPU が取れなくなる。退避は HF)。

## 2. 起動(SSH)

```bash
runpodctl ssh info <pod-id>            # ip / port / 鍵。stop→start のたびに port が変わる
ssh -i <鍵> -p <port> root@<ip>
```
Pod 上で:
```bash
# (a) トークン。Secrets で渡した場合は PID 1 にだけ入っているので SSH シェルに持ってくる
export HF_TOKEN=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^HF_TOKEN=//p')
#     渡していない場合は: huggingface-cli login  (uv pip で入れる。$HOME は揮発なので Pod 再作成のたび)

# (b) kit を落とす(初回だけ。以後はチェーンが自分で fetch する)
mkdir -p /workspace/parc/kit && cd /workspace/parc
uv venv --python 3.10 --seed /workspace/venv_boot && /workspace/venv_boot/bin/pip install -q huggingface_hub
apt-get update -qq && apt-get install -y -qq zstd bc
/workspace/venv_boot/bin/python -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download('katsukiono/parc2026-box', 'code/kit.tar.zst', repo_type='dataset', local_dir='/workspace/parc/payload'))"
tar --zstd -xf /workspace/parc/payload/code/kit.tar.zst -C /workspace/parc/kit

# (c) チェーン。SSH が切れても続くように setsid で起動し、ログを追う
mkdir -p /workspace/parc/state
setsid bash -c 'HF_TOKEN=$HF_TOKEN HF_PAYLOAD=katsukiono/parc2026-box bash /workspace/parc/kit/oft_gpu/runpod_collect.sh' \
  > /workspace/parc/state/chain.log 2>&1 < /dev/null &
tail -f /workspace/parc/state/chain.log
```
Jupyter(`JUPYTER_PASSWORD` を設定した場合のみ 8888 が立つ)のセルから回すなら
`!HF_PAYLOAD=katsukiono/parc2026-box bash /workspace/parc/kit/oft_gpu/runpod_collect.sh 2>&1 | tee -a /workspace/parc/state/chain.log`
(カーネルは PID 1 の子なので `HF_TOKEN` を継承する)。

ノブ(環境変数): `RP_NSIM`(教師あたりの sim 並列。既定 `(nproc-2)/3` を 2..8 に丸め)、`RP_TGT_*`(目標本数)、
`EP`(タスクあたり本数、既定 4 = seed 42〜45)、`RP_EXCL_BASE=1`(物差しと基タスクが同じものも落とす。Camera 40→24 種、
Sensor 40→11 種に減るので既定 0)、`RP_RATE_EST`(初回の成功率見込み 0.5)。

## 3. ステージと見込み

| ステージ | 内容 | 見込み |
|---|---|---|
| r01 | GPU / `/workspace` 空き ≥120GB / HF 認証(値は見ない)。無ければ指示を出して止まる | 1 分 |
| r02 | kit(`code/kit.tar.zst`)。必要ファイルと official プロトコル対応を検査 | 1 分 |
| r03 | LIBERO-plus コード + アセット 9.4GB(`init_files/libero_newobj` の実在も確認) | 10 分 |
| r04 | `venv_parc`(`box_setup.sh` を呼ぶ: torch 2.11 cu130 / fork transformers 検証 / mujoco 3.7.0 / EGL 描画ベンチ)+ msgpack | 15 分 |
| r05 | `venv_pi`(`finals_pi/requirements.txt`: transformers 5.5.4) | 10 分 |
| r06 | 重み(公開。トークン不要)。fingerprint を表示(npz の meta と照合できる) | 10 分 |
| r07 | サーバ起動(`finals_sub` :8200 / `finals_pi` :8300、`PARC_IMGFIX=1`)。「重みを読めていない」検出。各 1 本の疎通 | 5 分 |
| r08 | 収集。OFT レーン(objects→camera→noise)と π レーン(objects→noise)を並列。目標到達までランク表を先頭から消費 | 3〜6 時間 |
| r09 | 集計(`state/results/rp_summary.md`: カテゴリ×教師×成功本数・基タスク種・摂動 id 種・jerk 中央値) | 1 分 |
| r10 | `data/pool_rp_<教師>_<カテゴリ>.tar.zst.part_NN`(2GB 分割)+ `.sha256` を HF へ。アップロード後に一覧で実在確認 | 15〜30 分 |
| r11 | サーバ停止 | — |

合計 4.5〜8 時間 × X ドル/h ≈ **X ドル** + ボリューム 200GB × X ドル/GB/月(稼働中)。
必要エピソード数の見積り: (750+750)/0.5 + 700/0.55 + (400+400)/0.5 ≈ 5,900 本 × 約 250 步。
各 `say` 見出しに「この実行の経過分と $」を出す。**時間の幅は成功率と sim 並列数で決まる**(未実測)。

## 4. 途中で落ちたら

* ステージは「スタンプ(`/workspace/parc/state/stamps/`)AND 成果物の実在」で飛ばす。**同じコマンドをもう一度**打てば続きから。
* r08 は (教師, カテゴリ) ごとにランク表のカーソル(`state/cursor_*`)と既存 npz(`existing()` で「既にあり」)で再開する。
* Pod を stop→start した場合: `/workspace` は残るが `$HOME`(`~/.libero`, `~/.cache/huggingface/token`)と
  `/usr/share/glvnd` は消える → チェーンが毎回書き直す。サーバは死んでいるので r07 が `/health` を見て立て直す。
  SSH の port は変わる(`runpodctl ssh info` を再確認)。`HF_TOKEN` も SSH シェルに入れ直す。
* サーバログ: `state/logs/srv_oft.log`, `srv_pi.log`。収集ログ: `state/logs/collect_<教師>_<カテゴリ>_<n>.log`、レーン要約: `lane_*.log`。
* 0/0 が続く・「未登録」が並ぶ: `state/logs/rank_*.txt`(除外で候補が消えていないか)と `t1csv/`(プロセス別の T1_TASKS.csv)。
* π が 0% 続き: `srv_pi.log` に `without loading pretrained weights` が無いか(乱数モデル)。r07 で検出して止めるが、手で立てた時は見る。

## 5. 終わったら(課金停止)

```bash
runpodctl pod stop <pod-id>        # GPU 課金は止まる。/workspace のボリューム課金 X ドル/GB/月(200GB ≈ X ドル/月)は続く
runpodctl pod remove <pod-id>      # 全部消える(課金ゼロ)。r10 で HF に上がったのを確認してから
```
Console なら Pods → 該当 Pod → Stop / Terminate。**r10 の「OK: N files」を見てから terminate** する。
HF 側の確認(Mac): `python -c "from huggingface_hub import HfApi; print([f for f in HfApi().list_repo_files('katsukiono/parc2026-box', repo_type='dataset') if 'pool_rp_' in f])"`。

復元(Mac / 箱): `cat pool_rp_oft_camera.tar.zst.part_* | tar --zstd -x`(`sha256sum -c pool_rp_oft_camera.sha256` で照合)。

## 6. 箱(運営 GPU 環境)との違い

| | 箱(box_chain.sh) | Runpod(runpod_collect.sh) |
|---|---|---|
| 永続領域 | `$HOME`(自動)+ `~/data`(data-push) | `/workspace` だけ。`$HOME` と `/` は stop で消える |
| 退避 | `parc-home-sync data-push` | `HfApi.upload_file`(2GB 分割 tar + sha256) |
| 権限 | sudo | root(sudo 無し) |
| python3.10 | あり | 無い → `uv venv --python 3.10 --seed` |
| トークン | `~/data/.hf_token` から復元 | Secrets → PID 1。SSH では手で export |
| 収集器のプロトコル | `oft_server_ab.py`(ルート JSON) | `PARC_POLICY_PROTO=official`(採点と同じ msgpack `/reset` `/act`。提出物の policy_server をそのまま使う) |
| 並列 | 1 本 | (教師あたり N 本)× 2 教師。`PARC_T1_TASKS_CSV` でプロセス別の T1_TASKS.csv |

## 7. 未検証・推測で決めた所

* イメージのタグは Docker Hub 上の存在で選んだ。Console 上の公式テンプレート名としては未確認(cu130 の非クラスタ版が
  テンプレート一覧に無ければ Custom image で作る)。
* Ubuntu 24.04 で `uv venv --python 3.10` が管理版 CPython を落とす前提。uv が無ければ deadsnakes:
  `add-apt-repository -y ppa:deadsnakes/ppa && apt-get install -y python3.10 python3.10-venv python3.10-dev`。
* `venv_pi`(pi_chain.sh の p01 と同じ内容)は箱でも未実走。Mac では同じ requirements で π サーバが動いている(python 3.10)。
* `RP_NSIM` の式と「1 サーバに 3〜4 本で飽和」は見込み。r08 の各 pass 末尾に `秒/本` を出すので、それを見て
  `RP_NSIM_OFT` / `RP_NSIM_PI` を変えて再起動(続きから)。
* 成功率の初期見込み 0.5 は F44 の表(Camera OFT 55% / Sensor 52〜56%)から。Objects の実績は無い。
* 1 エピソード ≈ 3MB(JPEG q85)、失敗も保存するので 6,000 本で 18〜20GB。

---

# 学習: Track2 バランス配合(bal)を 1 エポック(`oft_gpu/runpod_train.sh`)

収集(r01〜r07)が済んだ同じ Pod で、`make_mix.py --leg bal`(7 カテゴリ × 1,500 本、pool_rp 込み)を
**勝者レシピと同じ学習設定**(lr 1e-4 / batch 1 × accum 16 / LoRA r32 / seed 0 = box_chain s20 の f5b)で
**1 エポック**回し、9,000 step ごとの中間 ckpt を残し、各 ckpt を対応評価(t2 40 / t1_ruler 90)して
f5b の曲線(2,000→61.8 / 9,000→66.2 / 18,000→72.1 / 27,000→72.8 / 36,000→68.4)と同じ step で並べる。
変数はデータ配合だけ。

## 1. Mac 側の準備(1 回)

```bash
cd ~/dev/PARC2026_pre
bash oft_gpu/pack_payload.sh kit          # bal_epoch.py / bal_curve.py / runpod_train.sh 入りの kit を HF に上げ直す
# Pod へ rsync(port/鍵は runpodctl ssh info)。置き場は /workspace/parc/pools/ 直下(名前は make_mix.py の SOURCE_GROUP と一致させる)
cd work && rsync -avP -e "ssh -p <port> -i <鍵>" \
  pool_oft pool_t2boost \
  pool_rp/pool_rp_oft_objects pool_rp/pool_rp_oft_camera pool_rp/pool_rp_oft_noise pool_rp/pool_rp_pi_objects pool_rp/pool_rp_pi_noise \
  lp_episode_labels.csv lp_jerk_cache.json \
  root@<ip>:/workspace/parc/pools/
```

| 置くもの | サイズ | 備考 |
|---|---|---|
| `pool_oft` | 2.7GB / 782 npz | Camera/Sensor/Background/Language/Objects の OFT 自己ロールアウト |
| `pool_t2boost` | 255MB / 161 npz | Sensor(Objects 63 ファイルはベース init で無効。make_mix が扱う) |
| `pool_rp_*`(5 つ) | 3.7GB / 1,238 npz | Pod で収集したものが `/workspace/parc/pools/` に**既にある**なら不要。Mac の `work/pool_rp/` 配下と同名 |
| `lp_episode_labels.csv` | 4.5MB | `classify_lp3.py` の出力。u03 の pool_lp 変換に**必須** |
| `lp_jerk_cache.json` | 1MB | 任意(無ければ u10 が lp の jerk を計算、数分) |
| `pool_pi05` | 6.6GB | **rsync 不要**。HF `data/pool_pi05.tar.zst` を u02 が fetch |
| `pool_lp` / `pool_lp_lang` | — | **rsync 不要**。u03 が Pod で全量生成(Sylvest/libero_plus_lerobot 15GB DL → 14,347 本 ≈ 14GB) |
| `dpo_data` | — | bal では使わない(`CAT_SOURCES` に無い)。fetch もしない |

Mac の `work/pool_rp/pool_rp_*` は Pod 側の `/workspace/parc/pools/pool_rp_*` と同名なので、`make_mix.py --sources` に
パスを並べるだけで `SOURCE_GROUP` の basename 判定が通る(Mac で使うときも `--sources work/pool_rp/pool_rp_oft_camera,...` と
フルパスを渡す。symlink は要らない)。

## 2. 起動

```bash
export HF_TOKEN=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^HF_TOKEN=//p')
mkdir -p /workspace/parc/state
setsid bash -c 'HF_TOKEN=$HF_TOKEN HF_PAYLOAD=katsukiono/parc2026-box bash /workspace/parc/kit/oft_gpu/runpod_train.sh' \
  > /workspace/parc/state/train.log 2>&1 < /dev/null &
tail -f /workspace/parc/state/train.log
```
u01 が収集チェーンのサーバ(`srv_oft_*` / `srv_pi_*`)を止める(VRAM を空ける)。収集が走っている間は起動しない。

### Track1 向けレグ(LEG=t1bal): T1 の 3 カテゴリだけを均等・高めの上限で

bal と同じ Pod・同じ 10 プール(pool_pi05 / pool_oft / pool_t2boost / pool_lp 全量 14,347 本 / pool_lp_lang 1,594 / pool_rp_* 5 つ)から、
`make_mix.py --leg bal --cats "Light Conditions,Background Textures,Language Instructions" --cap 2500` で配合し直す。
Light/Background は pool_lp が Pod では全量なので上限 2,500 まで届く。Language は pool_lp_lang 1,594 + pool_oft 186 が候補の全部で、
選抜後は約 1,400 本 → 複製で 2,500 に揃う(Mac の 8,810 本版 pool_lp での配合表は `results/` に無く、この文書の末尾の表を参照)。

```bash
LEG=t1bal BAL_CATS="Light Conditions,Background Textures,Language Instructions" BAL_CAP=2500 BAL_STEPS=60448 BAL_EVAL_STEPS="18000 27000 36000 END" \
  HF_PAYLOAD=katsukiono/parc2026-box bash /workspace/parc/kit/oft_gpu/runpod_train.sh 2>&1 | tee -a /workspace/parc/state/train_t1bal.log
```
(`setsid bash -c '...' > ... &` で包むのは bal と同じ。bal の u60 が走っている Pod で同時に起動して良い: ポートは 8110〜、
ディレクトリ・スタンプ・HF 置き場は全部 `t1bal` 名前空間。VRAM は学習 ~25GB + bal 評価 2 レーン 30GB で 96GB に収まる。)

### 既存レシピ「t2 レグ」を同じ物差しで(LEG=t2mix)

`make_mix.py --leg t2`(dpo_data 全部 + pool_pi05 の Robot Initial States。GROUPS.json / SELECT.json 無し、π 産 stride 10 一様 =
box_chain の s10/s20 と同じ入力・同じ学習経路)を、bal / t1bal と同じチェーン(中間 ckpt → t2 40 / t1_ruler 90 → `ab_curve.md`)で回す。
レグ名は末尾が英字でないと `bal_curve.py` が `eval_<leg><step>_*` を分解できない(`t2` は不可)ので **`LEG=t2mix`**。`t2*` なら `MIX_LEG=t2` が既定。1 エポック換算(`bal_epoch.py`)は GROUPS.json が無いので**無し** → `BAL_STEPS` 必須(勝者 f5b の 27,000 が目安)。

```bash
LEG=t2mix BAL_STEPS=27000 BAL_EVAL_STEPS="18000 27000" \
  HF_PAYLOAD=katsukiono/parc2026-box bash /workspace/parc/kit/oft_gpu/runpod_train.sh 2>&1 | tee -a /workspace/parc/state/train_t2mix.log
```
(u02 が `dpo_data` を HF `data/dpo_data.tar.zst` から `/workspace/parc/pools/dpo_data` に fetch する。bal 用プールと u03(pool_lp)は使わないので確認ごと飛ばす。
ポートは 8130〜(bal 8100 / t1bal 8110 と重ならない)。名前空間は `train_t2mix` / `runs/t2mix_s0` / `results/t2mix_*` / `eval_t2mix<step>_*` / HF `runs/t2mix/` / `zips/sub_t2mix.zip`。
配合表 `results/t2mix_mix.md` は make_mix の stdout(ファイル数・カテゴリ内訳)。Mac 実データでは 1,660 ファイル = dpo_data 204 + pool_pi05 RIS 1,456。)

Pod 側の前提(bal を一度回した後の状態をそのまま使う。**新たに rsync するものは無い**):
1. `/workspace/parc/pools/` に 10 プール一式(`pool_lp/LP_DONE`・`pool_lp_lang/LANG_DONE` 済み)と `lp_episode_labels.csv`。u02/u03 はスタンプで飛ぶ。
2. `/workspace/venv_parc`(`rp_ok`)・`/workspace/venv_pi`(`pi_ok`)・`/workspace/venv_boot`、`/workspace/parc/oft_model`(公開重み)、LIBERO-plus + アセット、finrepo(tier1 用)。
3. kit が本版(`make_mix.py` に `--cats`、`bal_curve.py` に `--ab`)。古ければ Mac で `bash oft_gpu/pack_payload.sh kit` → Pod で展開(u01 が grep で止める)。
4. `dpo_data` は不要(bal 同様 `CAT_SOURCES` に無い)。`BAL_STEPS` は下の式で **1 エポックの 0.5 倍**を渡す(bal の u10 が出す `t1bal_epoch.json` の `steps` を見てから決めるなら、まず `BAL_STEPS` 無しで起動し u10 の表示で止めて再起動しても良い。u10 はスタンプで再計算しない)。
5. step 0(ベース)の評価は `results/eval_bal0_{t2,t1r}/DONE` があれば symlink で再利用する(`BAL_EVAL_STEPS` に 0 を入れなくて良い)。u70 が `results/ab_curve.md`(bal / t1bal 横並び: t2 40 / 34 タスク / t1_ruler / カテゴリ別)を出す。

**STEPS(1 エポック相当)の式**: `samples = Σ_group Σ_episode 多重度 × ceil(steps/stride)` = 重み付き本数 × 平均境界サンプル/本。
t1bal は重み付き 3 × 2,500 = 7,500 本、平均は bal と同じ **約 16.1 サンプル/本**(Mac 実測 16.12、bal は 16.17) → 1 エポック ≈ **120,900 micro-step**
(Mac の 8,810 本版 pool_lp で `bal_epoch.py` 実測 120,889。Pod の全量 pool_lp でも本数は cap で同じ 7,500 なので ±数 % の範囲)。
その 0.5 倍 = **60,448**(accum 16 の倍数に切上げ)。0.528 秒/step で 8.9 時間 ≈ X ドル。評価は 18k/27k/36k/END の 4 点。

ノブ(環境変数): `LEG`(既定 bal。他の名前は末尾英字)、`MIX_LEG`(bal | t2。LEG=t2* なら t2 が既定。t2 は `BAL_STEPS` 必須)、`BAL_CATS`(make_mix `--cats`、空=7 カテゴリ)、`EVAL_PORT0`(bal 8100 / t2* 8130 / 他 8110)、
`BAL_EPOCHS`(既定 1。0.5 で半エポック)、`BAL_STEPS`(STEPS 直接指定)、`BAL_SAVE_EVERY`(9000)、
`BAL_EVAL_STEPS`(既定 `"0 9000 18000 27000 36000 45000 END"`。0=ベース、END=終点。ckpt は全部残るので後から足せる)、
`BAL_EVAL_PAR`(評価レーン数、既定 2。ckpt ごとにポート 8100+i、VRAM/ディスク 15GB ずつ)、`EVAL_EPS`(4)、
`TIER1_EPS`(5)、`BAL_UP_ZIP`(1: 終点 zip を HF へ)、`BAL_RESTART=1`(中断 run を退避して最初から)、`LP_WORKERS`(12)。

## 3. ステージと見込み

| ステージ | 内容 | 見込み |
|---|---|---|
| u01 | GPU / 空き ≥60GB / HF 認証 / kit が bal 対応(GROUPS.json・SELECT.json・pool_rp・PARC_T1_TASKS_CSV を grep)/ venv・重み / vendor が fork | 1 分 |
| u02 | `pool_pi05` を HF から fetch。rsync 済みプールと `lp_episode_labels.csv` の実在確認(無ければ rsync コマンドを出して止まる) | 5 分 |
| u03 | `Sylvest/libero_plus_lerobot` を `/workspace/parc/lp_src` に DL → `lp_to_npz.py --workers 12`(上限無し)→ `pool_lp`。`make_lang_pool.py` → `pool_lp_lang` | 60〜90 分 |
| u10 | `make_mix.py --leg bal --cap 1500 --sources <10 プール>` → `train_bal/data_bal`、配合表 `results/bal_mix.md`。`bal_epoch.py` で 1 エポック → `STEPS` | 5 分 |
| u15 | 20 step ベンチ(batch 1 × accum 16 固定、秒/step と学習サンプル数を記録。bal_epoch の換算と突合) | 10〜20 分(全 JPEG 読込込み) |
| u20 | 学習 `--steps STEPS --save-every 9000`。ckpt は `/workspace/parc/runs/bal_s0/ckpt_*` に**全部残す**。10 分ごとの見張りが出来た ckpt を HF `runs/bal/` へ退避 | **STEPS × 0.53 秒** |
| u40 | 終点アダプタを単体で焼き込み(`soup_from_adapters --a=--b`、soup 無し)→ `zips/sub_bal.zip`(compile 検査・パス潰し・20GB 検査) | 15 分 |
| u50 | 公式 `evaluate.sh`(track2 / track1、5 ep)。展開先を `/workspace/parc/tmp`、起動猶予 1200 秒にした複製 `evaluate_ws.sh` で回す(コンテナディスク 30GB に 15GB 展開できない) | 30〜60 分 |
| u60 | 各 ckpt: 焼き込み → `oft_server_ab.py` → `collect_dpo.py`(PARC_EVAL=1, seed 200〜, `t2_tasks` 40 × 4 / `t1_ruler` 90 × 4)。終点は zip と**同じ焼き込み**を評価。終わった焼き込みは削除 | ckpt あたり 520 本 ≈ 1.5〜3 時間 ÷ レーン数 |
| u70 | `bal_curve.py` → `results/<LEG>_curve.md`(t2 / t1_ruler / カテゴリ別、f5b 参照付き)+ `results/ab_curve.md`(全レグ横並び) | — |
| u90 | HF `runs/bal/`: `ckpt_N.tar.zst.part_*`(各 ~0.6GB)、`bal_results.tar.zst`、`bal_curve.md`、`bal_mix.md`、`bal_epoch.json`、`sub_bal.zip.part_*`(15GB、最後に 1 回) | 30〜60 分 |
| u99 | 「Pod を stop/terminate せよ」 | — |

### STEPS(1 エポック)の計算

`bal_epoch.py`: `samples = Σ 多重度 × ceil(steps/stride)`(GROUPS.json / SELECT.json / npz meta の steps)、`STEPS = ceil(samples / batch)` を accum の倍数に切上げ。

**Mac で事前計算(pool_rp 込み、cap 1500)**: 重み付き 10,500 本 × 平均 16.17 境界サンプル/本 = **169,801 サンプル → STEPS = 169,808**(更新 10,613 回)。
0.528 秒/step で **約 25 時間 ≈ X ドル**。設計時の概算「6〜7 万 micro-step ≈ 10 時間」は 1 本あたりの境界サンプル数を
6 と見ていたぶん **2.5 倍の過小**だった(エピソード中央値 ~160 步 ÷ stride 10 ≈ 16)。
中間 ckpt は 9,000 ごと(9k … 162k)+ 終点 = 19 本 × ~0.6GB。既定の評価点は 0 / 9k / 18k / 27k / 36k / 45k / 終点。

合計の目安(BAL_EVAL_PAR=2): u03 1.5h + 学習 25h + zip/tier1 1.5h + 評価 7 点 × 2.5h ÷ 2 ≈ 9h + 退避 1h ≈ **38 時間 ≈ X ドル**
+ ボリューム。半エポック(`BAL_EPOCHS=0.5`、STEPS 84,912、12.5h)なら ≈ 25 時間 ≈ X ドル。

## 4. 途中で落ちたら

* 同じコマンドをもう一度。ステージは「スタンプ AND 成果物」。u60 は (ckpt, セット) ごとにスタンプし、収集器は既存 npz を飛ばすので続きから。
* **学習に再開機構は無い**(optimizer 状態を保存しない)。u20 の途中で死ぬと、再実行は「中間 ckpt が残っている」と出して学習を飛ばし、
  **ある ckpt だけ**を評価する。最初からやり直すなら `BAL_RESTART=1`(古い run は `runs/bal_s0_aborted_<日時>` に退避、削除しない)。
  10 分ごとの見張りが出来た ckpt を HF に上げているので、Pod が消えても曲線の材料は残る。
* 0/100 や「重みを読めていない」: `state/logs/srv12_bal<step>_<set>.log` と `bake_<step>.log`(焼き込みで代表層が動いたか)。
  ディスク枯渇で保存に失敗した ckpt は乱数モデルになる(memory parc2026-disk-full-silent-eval)。
* Pod を stop→start: `$HOME`(`~/.libero`)と `/usr/share/glvnd` は u01 が毎回書く。SSH port と `HF_TOKEN` は入れ直す。

## 5. 終わったら

`u90` の「OK: N files」を見てから `runpodctl pod stop <pod-id>`(ボリューム課金は残る)/ `remove`(全部消える)。
Mac で曲線表を取り込む:
```bash
python -c "from huggingface_hub import hf_hub_download as d; print(d('katsukiono/parc2026-box','runs/bal/bal_curve.md',repo_type='dataset',local_dir='/tmp/bal'))"
mkdir -p results && cp /tmp/bal/runs/bal/bal_curve.md results/bal_curve.md
```
評価 npz(`bal_results.tar.zst`)を落とせば `oft_gpu/task_breakdown.py` でタスク別勝敗も出せる。

## 6. 推測で決めた所(未実走)

* **秒/step 0.528 は箱(RTX PRO 6000)の実測**。Runpod の同 GPU でも同程度と仮定。u15 が実測して見込みを出し直す。
* **評価の秒/本**(10〜20 秒)は L4 実測(79 分/256 本)からの当て推量。RTX PRO 6000 + 2 レーンでの実測は無い。
* `lp_to_npz.py --workers 12` の所要は Mac(2 workers)からの外挿。CPU コア数が少なければ `LP_WORKERS` を下げる。
* `evaluate_ws.sh`(展開先と起動猶予だけ変えた複製)は公式 `evaluate.sh` の書式に依存する(sed が効かなければ止まる)。
* 終点の焼き込みを zip と評価で共用するのは「評価ビット = 提出ビット」のため。中間 ckpt は zip にしないので焼き込み後に削除する。
* u60 の 2 レーン並列は「OFT サーバは 1 サーバ 1 クライアント」を守り、ckpt ごとにサーバとポートを分ける。CPU(sim 2 本)と VRAM(30GB)は 96GB Pod なら余裕。
* LEG≠bal を bal と**同時**に走らせるのは未実走。学習(~25GB)+ bal 評価 2 レーン(30GB)の VRAM は収まる見込みだが、CPU(sim)と
  ディスク(焼き込み 15GB × レーン + ckpt)は `guard_disk` が止める側。u01 の「収集サーバ停止」は `srv_oft_*`/`srv_pi_*` だけで、bal の評価サーバ(`srv12_*`)には触らない。
* t1bal の 1 エポック 120,900 は Mac の 8,810 本版 pool_lp での実測。Pod の全量 pool_lp では Light/Background の候補が増えるが、
  cap で 2,500 に切るので本数は同じ、平均境界サンプル数がエピソード長の分布でわずかに動くだけ。u10 が Pod で出し直す。

### 参考: Mac(pool_lp 8,810 本版)での t1bal 配合表(`--cats` 3 カテゴリ、cap 2500、2026-09-06)

| カテゴリ | pool_pi05 | pool_oft | pool_lp | pool_lp_lang | 一意 | 重み付き | 基タスク種 | 扱い |
|---|---|---|---|---|---|---|---|---|
| Light Conditions | 1683 | 0 | 817 | 0 | 2500 | 2500 | 39 | 上限で抽出 |
| Background Textures | 0 | 150 (300) | 1139 (2200) | 0 | 1289 | 2500 | 39 | ×1.94 複製 |
| Language Instructions | 0 | 186 | 0 | 1196 (2314) | 1382 | 2500 | 40 | ×1.81 複製 |
| 合計 | | | | | 5171 | 7500 | 40 | |

stride 群: stride10 1,683 / stride8 336 (486) / human 3,152 (5,331)。境界サンプル 120,889 = 7,500 × 16.12。Pod では pool_lp が全量なので
Background の pool_lp 候補が増え複製率が下がる(Language は Pod でも候補は同じ 1,594 + 186)。
