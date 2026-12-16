# RDF2TAG

[English](README.md) | **日本語**

RDF Portal (https://rdfportal.org/) が公開している各データセットの N-Triples を取得し、
TSV 化 → グラフ／文書への分割・結合を経て **TAG（Text Attributed Graph：ノードに
テキストが紐づいたグラフ）** 形式のタグ付きトリプルを生成するパイプラインと、その成果物を
使って知識グラフ埋め込み（KGE）モデルのベンチマークを行う一式のコード・データをまとめた
リポジトリです。

以下、ディレクトリ・ファイルごとに「現在それが何をするものか」を説明します。

## 全体の処理の流れ

```
data00/ (生 .nt.gz)
   │ 01to_tsv.py
   ▼
data01/ (6列 TSV)
   │ 02to_tag1.py
   ▼
data02/ (*.graph.tsv / *.literal.tsv)
   │ 03to_tag2.py
   ▼
data02/ (*.doc.tsv が追加生成される)
   │ 04to_tag3.py
   ▼
data03/ (*.tag.tsv … doc 付きの最終トリプル)
   │ benchmark_full/data_prep_data03.py → run_data03.py
   ▼
benchmark_full/data/, results/ （KGE 学習用データとベンチマーク結果）
```

各段階は `.pipeline_state/<dataset>/<stage>.done` というマーカーファイルで完了済みかどうかを
管理しており、同じコマンドを何度実行しても未完了の部分だけが再実行されます（中断・再実行に
対して安全な設計）。

---

## リポジトリ直下のスクリプト

### パイプライン本体（00〜04）

| ファイル | 役割 |
|---|---|
| `00download.py` | RDF Portal から `*.nt.gz` を `data00/<dataset>/` にダウンロードする。 |
| `01to_tsv.py` | `data00/` の N-Triples を 6 列（node1種別・relation種別・node2種別・node1・relation・node2）の TSV に変換し `data01/` に出力する。 |
| `02to_tag1.py` | `data01/` の TSV を、node2 が URI の行（`*.graph.tsv`）と LITERAL の行（`*.literal.tsv`、ソート済み）に振り分けて `data02/` に出力する。 |
| `03to_tag2.py` | `data02/*.literal.tsv` を node1 ごとに集約し、1ノードにつき1行の「ドキュメント」（そのノードが持つ relation/value の並び）として `data02/*.doc.tsv` に出力する。 |
| `04to_tag3.py` | `data02/*.graph.tsv` と `data02/*.doc.tsv` を結合（inner join）し、各エッジの node1・node2 それぞれに紐づく doc 文字列を付加した 8 列の最終データを `data03/*.tag.tsv` に出力する。DuckDB（ディスクバック接続）を使用し、バッチ単位でコネクションを張り直すことで大規模データでも安定して動作するようにしている。 |

### サマリー生成（各ステージの統計・グラフ）

| ファイル | 役割 |
|---|---|
| `01summary.py` | `data01/` の行数・ノード種別分布などを集計し `summaries/<dataset>/summary01.txt` に出力する。 |
| `02summary.py` | `data02/*.graph.tsv` / `*.literal.tsv` の行数・relation種類数などを集計し `summaries/<dataset>/summary02.txt` に出力する。 |
| `03summary.py` | `data02/*.doc.tsv` のペア数・文字列長などを集計し `summaries/<dataset>/summary03.txt` に出力する。 |
| `04summary.py` | `data03/*.tag.tsv` の行数・doc 結合率などを集計し `summaries/<dataset>/summary04.txt` に出力する。 |
| `04summary_hist.py` | `data03/*.tag.tsv` の doc1/doc2 の文字列長ヒストグラムを `summaries/<dataset>/summary04_hist.png` に出力する。 |
| `04summary_hist_counts.py` | doc1/doc2 の文字列長ヒストグラムを数値で `summaries/<dataset>/summary04_hist_counts.json` に出力する（全データセットの統合統計で使用）。2GB を超えるデータセットは、無作為に抽出した行から推定する。`--all` で未集計のデータセットをまとめて処理する。`run_pipeline.py` には含まれないため、手動で実行する。 |
| `04summary_edge.py` | `data03/*.tag.tsv` における relation（エッジ種別）の出現頻度を集計し、`summaries/<dataset>/summary04_edge.txt` と棒グラフ `summary04_edge.png` を出力する。 |

### オーケストレーション・ユーティリティ

| ファイル | 役割 |
|---|---|
| `run_pipeline.py` | 1 データセットに対して 00〜04 の各ステージとサマリー生成をまとめて実行するドライバ。各ステージは `.pipeline_state/` のマーカーを見て完了済みならスキップする。 |
| `run_all_datasets.py` | RDF Portal 上の全データセットに対して `run_pipeline.py` を順番に実行するマスタードライバ。1 つのデータセットが失敗しても次に進む。 |
| `rdfportal_registry.py` | RDF Portal の N-Triples 一覧ページからデータセット名の一覧を取得し、`rdfportal_datasets.json` にキャッシュする。 |
| `rdfportal_datasets.json` | `rdfportal_registry.py` が生成する、RDF Portal 上の既知データセット名一覧のキャッシュファイル。 |

---

## データ・状態用ディレクトリ

| ディレクトリ | 内容 |
|---|---|
| `data00/<dataset>/` | ダウンロードした生の `*.nt.gz`（サブディレクトリ構造があるデータセットはそのまま保持）。 |
| `data01/<dataset>/` | 6 列 TSV 化された中間データ。 |
| `data02/<dataset>/` | `*.graph.tsv`（URI-URI の行）・`*.literal.tsv`（URI-LITERAL の行、ソート済み）・`*.doc.tsv`（ノードごとの集約ドキュメント）。 |
| `data03/<dataset>/` | 最終成果物の `batch*.tag.tsv`（graph と doc を結合した 8 列データ、詳細は次節）。このパイプラインの最終出力であり、後続のベンチマーク処理の入力になる。 |
| `.pipeline_state/<dataset>/` | 各ステージ（`00download.done` など）の完了マーカー。空ファイルで、存在すること自体が「完了」を意味する。 |
| `summaries/<dataset>/` | 各 `*summary*.py` が出力するテキスト集計・グラフ画像。 |
| `logs/` | `run_all_datasets.py` 自体のログ（`run_all_datasets.log` など）と、`logs/pipeline/<dataset>/` 以下に各ステージ・各データセットごとの実行ログ。 |

### `data03/*.tag.tsv` の詳細（TAG 形式）

パイプラインの最終出力。**8 列タブ区切り**で、RDF のトリプル（node1 --relation--> node2）
1件につき、両端のノードに紐づく doc 文字列を付加した 1 行になっています。

| 列 | 内容 |
| --- | --- |
| 1 | node1 タイプ（`URI` / `LITERAL`） |
| 2 | relation タイプ |
| 3 | node2 タイプ |
| 4 | node1 ID（URI） |
| 5 | relation ID（URI） |
| 6 | node2 ID（URI） |
| 7 | node1 に紐づく doc 文字列 |
| 8 | node2 に紐づく doc 文字列 |

**doc 文字列（列 7・8）の区切り文字**: `03to_tag2.py` が、そのノードを node1 とする
他の全トリプル（`*.literal.tsv` 由来）を1つの文字列に集約したもので、次の形式です。

```
<ノード自身の URI>###<relation1の URI>|||<値1>###<relation2の URI>|||<値2>### ...
```

- 先頭セグメントはノード自身の URI（`|||` は含まない）。
- 2 番目以降の各セグメントは `relation の URI` と `値` を `|||`（セグメント内の区切り、
  `03to_tag2.py --sep1`、既定値）で連結したもの。
- セグメント同士は `###`（セグメント間の区切り、`03to_tag2.py --sep2`、既定値）で連結。

例（`chembl` の実データより、一部省略）:

```
http://rdf.ebi.ac.uk/resource/chembl/molecule/CHEMBL14130###http://rdf.ebi.ac.uk/terms/chembl#chemblId|||CHEMBL14130###http://www.w3.org/2000/01/rdf-schema#label|||P-NITROPHENOL### ...
```

---

## `benchmark_full/` — データセットごとの KGE ベンチマーク

`data03/*.tag.tsv` が揃ったデータセットそれぞれに対して、知識グラフ埋め込み（KGE）モデルの
学習・評価を行う一式。

| ファイル / ディレクトリ | 役割 |
|---|---|
| `data_prep_data03.py` | `data03/*.tag.tsv` から `data/<dataset>/` を生成する（生成方法は次節参照）。 |
| `run_data03.py` | `data/<dataset>/` を使い、8 種類の KGE モデル（`models.py`）を負例サンプリング方式（`train_eval_ns.py`）で学習・評価するグリッドランナー。結果は `results/results_<dataset>.jsonl` に追記される。エンティティ数が多すぎて GPU メモリに収まらないと判断した場合は、学習を行わず安全にスキップする（詳細は後述）。 |
| `models.py` | 8 種類の KGE スコアリングモデルの実装（全モデル共通のインターフェースを持ち、同一の学習・評価ループで扱える）。 |
| `train_eval.py` | 1-vs-all（全エンティティに対する softmax）方式の学習・フィルタ済みランキング評価の共通実装。比較的小規模なデータセット（`run_openbiolink.py` など）で使用。 |
| `train_eval_ns.py` | エンティティ数が膨大で 1-vs-all が現実的でないデータセット向けの、負例サンプリング方式の学習・サンプリング評価の共通実装（`run_data03.py` が使用）。 |
| `splits.py` | トリプル集合から train/valid/test を分割するユーティリティ（`random` / `random_clean` の2方式）。`random_clean` はノードペアの漏洩（train にある (h,t) ペアが valid/test にも現れる）を除去する。 |
| `data_prep_openbiolink.py` / `run_openbiolink.py` | 外部の参照データセット OpenBioLink を同じ枠組みで学習・評価するための一式（固定の比較対象として利用）。 |
| `mem_guard.py` | 長時間動作する学習プロセス自身の RSS＋swap 使用量を監視し、システム全体のメモリ上限に近づいたら即座にプロセスを終了させる安全装置（GPU メモリではなく、ホストの RAM＋swap を見るもの）。 |
| `run_all_benchmarks.py` | 00〜04 パイプラインが完了している全データセットに対して `data_prep_data03.py` → `run_data03.py` を順に実行するドライバ。 |
| `run_all_benchmarks.sh` | `run_all_benchmarks.py` を一度だけ実行するシェルスクリプト（`./run_all_benchmarks.sh`）。新しくパイプラインが完了したデータセットが増えたタイミングなどで、必要なときに手動で実行する。 |
| `make_report.py` | `results/*.jsonl` と `data/<dataset>/<split>/stats.json` から `report_ja.html`（日本語）と `report_en.html`（英語）のベンチマーク結果レポートを生成する。 |
| `report_text_ja.py` / `report_text_en.py` | `make_report.py` が使う日本語・英語の文章。片方を変更したらもう片方も合わせて更新する。 |
| `data/<dataset>/` | `data_prep_data03.py` の出力一式（生成方法は次節参照）：`entity2id.tsv` / `relation2id.tsv`（語彙）、`proj/` `vocab_parts/`（中間データ）、`random/` `random_clean/`（各分割方式の `train.tsv` / `valid.tsv` / `test.tsv` と `stats.json`）。 |
| `results/results_<dataset>.jsonl` | `run_data03.py` が追記していく、(データセット, 分割方式, モデル) ごとの学習・評価結果。 |
| `logs/` | `data_prep_data03.py` / `run_data03.py` の実行ログ（データセットごと）。 |
| `report_ja.html` / `report_en.html` | `make_report.py` が生成するベンチマーク結果の HTML レポート（日本語 / 英語）。 |

### `benchmark_full/data/<dataset>/` の生成方法

`data_prep_data03.py --dataset <dataset> --stage all` を実行すると、`data03/<dataset>/*.tag.tsv`
（全シャード、サブサンプリングなし）から以下の5ステージを順に実行し、`data/<dataset>/` 以下に
出力する。各ステージは出力が既にあればスキップされるため、中断しても安全に再実行できる
（`--stage N` で特定ステージのみ実行することも可能）。

1. **stage1（射影）**: シャードごとに並列実行。各 `*.tag.tsv` の head/relation/tail 列（テキスト）
   を抽出して `data/<dataset>/proj/<shard>.tsv` に書き出すと同時に、そのシャード内で重複排除した
   エンティティ／リレーションの一覧を `data/<dataset>/vocab_parts/<shard>.{ent,rel}.txt` に書き出す。
2. **stage2（語彙統合）**: 外部ソート（`sort -u`）で全シャード分の vocab_parts を統合・重複排除し、
   `entities_sorted.txt` / `relations_sorted.txt` を作成。その行番号をそのまま ID として
   `entity2id.tsv` / `relation2id.tsv`（`id\tlabel` 形式）を生成する。
3. **stage3（ID変換・分割）**: entity2id / relation2id をメモリ上にロードし、シャードを固定順で
   1パス処理しながら各トリプルを ID 化。`random.Random(42)` を1トリプルごとに1回進めて
   80/10/10 の比率で train/valid/test に振り分け、`data/<dataset>/random/{train,valid,test}.tsv`
   （ID 化済みトリプル）に書き出す。
4. **stage4（inductive-safe クリーンアップ）**: valid/test に含まれるトリプルのうち、train に
   一度も出現しないエンティティ／リレーションを参照するものを train 側に移動し、
   `random/{train,valid,test}.tsv` を更新する。
5. **stage5（random_clean）**: stage3/4 で確定した `random/` の分割に対し、ノードペア漏洩
   （train にある (head, tail) ペアが valid/test にも現れること）を除去したバージョンを
   `data/<dataset>/random_clean/{train,valid,test}.tsv` として別途生成する。

超大規模データセット（数十億トリプル級）でもメモリに乗り切るよう、stage3 以降の
エンティティ／リレーション ID 照合はディスク上の mmap＋二分探索（`DiskIdIndex`）や
外部ソート（`SortedKeySet`）を用いた、メモリ使用量を抑えた実装になっている。

### 大規模データセットの除外（GPU メモリによる事前判定）

`run_data03.py` は学習グリッドを開始する前に、`entity2id.tsv` の行数（エンティティ数）から
ピーク GPU メモリ使用量を見積もり、GPU の実使用可能容量を超えると判断した場合はそのデータセット
全体をスキップする（確実に失敗する学習のために、多時間かかるバンドル読み込みを繰り返す無駄を
避けるため）。

- 見積もり式: `ピーク使用量(byte) = entity数 × dim × (62e9 / (83,960,622 × 60))`
  （dim=60 固定。係数は chembl の実測値 —— 83,960,622 エンティティ・dim=60 で全8モデル中の
  ピークが約 62GB だったこと —— から算出した、エンティティ数・dim に対して線形なキャリブレーション）。
- 実使用可能容量 = GPU 総メモリ × **80%**（残り20%はアクティベーションやメモリ断片化などの
  ための余白）。
- 見積もりピークがこの実使用可能容量を超えるデータセットは、学習を一切行わずスキップする。

---

## `report/` — 進捗・状態レポートの生成

パイプラインやベンチマークの実行結果（ログ・サマリー・状態ファイル）だけを読み取り、
何も実行・変更せずに HTML レポートを組み立てるスクリプト群。

| ファイル | 役割 |
|---|---|
| `build_dataset_report.py` | `summaries/` `.pipeline_state/` `benchmark_full/{data,results}/` を集計し、各データセットの 00〜04 パイプラインの進捗と KGE ベンチマークの状況をまとめた `dataset_report_ja.html`（日本語）と `dataset_report_en.html`（英語）を生成する。 |
| `build_work_report.py` | `logs/` `summaries/` `benchmark_full/logs/` を集計し、各ステージの所要時間・ディスク使用量・失敗状況などインフラ運用目線のレポート `work_report.html` を生成する。 |
| `overall.py` | `dataset_report` の「全データセットの統合統計」の節を生成する。`summaries/` などの既存の集計を合算し、総数・分布・データセット間のばらつきを計算する。 |
| `common.py` | 上記 2 つのレポート生成スクリプトが共有するパース処理・グラフ描画（インライン SVG）のヘルパー。 |
| `dataset_report_ja.html` / `dataset_report_en.html` / `work_report.html` | 上記スクリプトの出力。パイプラインが進むたびに再生成することで最新の状態を反映できる。 |

### GitHub Pages での公開

公開用ファイルだけを置いた `gh-pages` ブランチのルートから配信する（`main` とは履歴を共有しない）。

| ページ | 日本語 | 英語 |
|---|---|---|
| ランディングページ（`gh-pages` の `index.html`） | https://kojima-r.github.io/RDF2TAG/ | 同左（日英併記） |
| データセット処理結果 | https://kojima-r.github.io/RDF2TAG/report/dataset_report_ja.html | https://kojima-r.github.io/RDF2TAG/report/dataset_report_en.html |
| KGE ベンチマーク結果 | https://kojima-r.github.io/RDF2TAG/benchmark_full/report_ja.html | https://kojima-r.github.io/RDF2TAG/benchmark_full/report_en.html |

`gh-pages` は worktree として `../RDF2TAG-pages` にチェックアウトしておく
（無い場合は `git fetch origin && git worktree add ../RDF2TAG-pages gh-pages`）。
更新手順（リポジトリのルートで実行）:

```bash
(cd benchmark_full && python3 make_report.py)
python3 04summary_hist_counts.py --all
python3 report/build_dataset_report.py
cp --parents benchmark_full/report_{ja,en}.html report/dataset_report_{ja,en}.html summaries/*/summary04_hist.png ../RDF2TAG-pages/
git -C ../RDF2TAG-pages add -A
git -C ../RDF2TAG-pages commit -m "Update reports"
git -C ../RDF2TAG-pages push
```

---

## `viewer/` — データ可視化ビューワー

| ファイル | 役割 |
|---|---|
| `prepare_data.py` | `data03/*.tag.tsv` から一部のエッジをランダムサンプリングし、ブラウザで描画可能なサイズのグラフ JSON（`data/graph.json`）を生成する。 |
| `index.html` | `data/graph.json` を cosmos.gl で描画する、ブラウザ上のグラフビューワー。 |
