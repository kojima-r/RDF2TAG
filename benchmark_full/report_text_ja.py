"""Japanese text for make_report.py (counterpart: report_text_en.py -- keep both in sync: same UI
keys, same element ids, same placeholders).

GLOSSARY_HTML / MODELS_HTML are plain (non f-string) constants so the LaTeX braces inside them
never collide with f-string brace escaping; body() just references them by name.
"""

UI = {
    "title": "KGE フルスケール ベンチマークレポート",
    "split_label": {"random": "ランダム 80/10/10", "random_clean": "ランダム + リーク除去"},
    "not_run": "未実行",
    "model": "モデル",
    "params": "パラメータ数",
    "params_tip": "このモデルの学習可能パラメータ数（埋め込み + 追加の層）。",
    "epochs": "エポック",
    "epochs_tip": "早期終了までに実際に実行した学習エポック数 -- 用語集 &rarr; 早期終了 / patience を参照。",
    "time": "時間",
    "time_tip": "学習と最終評価を合わせた総実行時間（実時間）。",
    "head": "ヘッド予測",
    "tail": "テイル予測",
    "mrr_tip": "Mean Reciprocal Rank（平均逆順位） -- 用語集を参照。",
    "hits_tip": "正解が上位 {k} 位以内に入ったテストトリプルの割合 -- 用語集 &rarr; Hits@k を参照。",
    "lit": "文献値 テイル MRR",
    "lit_tip": "LibKGE が公開している OpenBioLink-HQ での同モデルのテイル方向 MRR（Ott et al.）。外部の参考値であり、"
               "完全に同条件の比較を保証するものではない。表の上の注記を参照。",
    "exhaustive": "全候補・フィルタ済み",
    "exhaustive_tip": "データセットの全 180,992 エンティティに対する順位。同じクエリに対する他の既知の正解は、"
                      "あらかじめ候補から除外する（「フィルタ済み」） -- 用語集を参照。",
    "sampled": "サンプリング・フィルタ済み",
    "sampled_tip": "正解と、ランダムに抽出した他のエンティティに対する順位（数千万規模になり得る全エンティティは対象としない）。"
                   "抽出した候補に含まれる他の既知の正解は、あらかじめ除外する（「フィルタ済み」）。近似値であり、"
                   "用語集とこの節の上の注記を参照。",
    "stats_missing": "stats.json がありません（この分割のデータ準備が未完了）",
    "stats": {
        "num_entities": "エンティティ",
        "num_relations": "リレーション",
        "num_train": "train",
        "num_valid": "valid",
        "num_test": "test",
        "num_moved_to_train_for_inductive_safety": "train へ移動（未知エンティティ対策）",
        "num_train_triples_removed_for_leakage": "train から除去（リーク対策）",
        "num_valid_dropped_after_cleanup": "除去後に除外した valid",
        "num_test_dropped_after_cleanup": "除去後に除外した test",
    },
    "index_dataset": "データセット",
    "index_runs": "完了した実行数",
    "no_datasets": "data_prep_data03.py まで処理された RDF Portal データセットはまだありません。リポジトリのルートで "
                   "<code>00download.py --dataset &lt;name&gt;</code>（または <code>--all</code>）と 00〜04 "
                   "パイプラインを実行し、続けてこのディレクトリで <code>data_prep_data03.py --dataset "
                   "&lt;name&gt; --stage all</code> と <code>run_data03.py --dataset &lt;name&gt;</code> "
                   "を実行してください。",
}

GLOSSARY_HTML = r"""
<section class="glossary" id="glossary">
  <h2>このレポートの読み方 &mdash; 主な用語</h2>
  <p class="muted">以下の表や設定で使う用語を、知識グラフ埋め込み（KGE）の評価に馴染みのない読者向けに
  説明します。MRR / Hits@k / フィルタ済みランキングをご存じの方は、結果まで読み飛ばしてください。</p>

  <h3>タスク</h3>
  <dl class="gloss">
    <dt id="gloss-triple">エンティティ、リレーション、トリプル、埋め込み</dt>
    <dd>知識グラフは <strong>(ヘッドエンティティ, リレーション, テイルエンティティ)</strong> というトリプルの集合です
      （例: <em>(アスピリン, 治療する, 頭痛)</em>）。KGE モデルは、各エンティティと各リレーションに対応する数値ベクトル
      （<strong>埋め込み</strong>）を学習し、そのベクトルから<strong>スコア関数</strong> $f(h,r,t)$ を計算します。
      スコアは正しいトリプルで高く、誤ったトリプルで低くなるように学習されます。ベクトルの長さが
      <strong>埋め込み次元</strong>です（以下の設定表の <code>dim</code>）。</dd>
    <dt id="gloss-headtail">ヘッド予測 / テイル予測</dt>
    <dd><strong>テイル予測</strong>: 不完全なトリプル $(h, r, ?)$ に対し、すべての候補エンティティを $f(h,r,t)$ で
      順位付けし、正解のテイル $t$ が何位になるかを調べます。<strong>ヘッド予測</strong>はその逆の $(?, r, t)$ です。
      以下のすべての表で、両者を別々に評価しています。</dd>
  </dl>

  <h3>評価指標</h3>
  <dl class="gloss">
    <dt id="gloss-filtered">フィルタ済みランキング &mdash; 全候補とサンプリング</dt>
    <dd>テストトリプルの候補を順位付けする際、同じクエリに対する<strong>他の</strong>既知の正解は、あらかじめ候補から
      除外します（「フィルタ済み」）。そうしないと、ある正解を別の正解より上位にしただけでモデルが不当に減点されて
      しまうためです。<strong>全候補</strong>は、データセットの全エンティティに対するフィルタ済みランキングです
      （OpenBioLink の 180,992 エンティティで使用。厳密な値）。<strong>サンプリング</strong>は、正解と、ランダムに
      選んだ一部のエンティティだけに対するフィルタ済みランキングです。大規模な RDF Portal データセット
      （例: 約8,400万エンティティの chembl）では、テストトリプルごとに全エンティティを順位付けすることが
      計算量的に不可能なため、この近似を使います。</dd>
    <dt id="gloss-rank">順位（rank）</dt>
    <dd>$\text{rank} = 1 + n$。$n$ は、除外後に残った候補のうち、正解のエンティティよりスコアが真に高いものの数です。
      同点の場合は正解に有利になるように扱います（楽観的な順位付け）。</dd>
    <dt id="gloss-mrr">MRR（Mean Reciprocal Rank、平均逆順位）</dt>
    <dd>
      $$ \text{MRR} = \frac{1}{N}\sum_{i=1}^{N} \frac{1}{\text{rank}_i} $$
      $N$ 件の全テストトリプルでの平均です。0（正解が上位にまったく現れない）から 1（常に1位）までの値を取り、
      この分野で最もよく引用される要約指標です。</dd>
    <dt id="gloss-hits">Hits@k</dt>
    <dd>正解のエンティティの順位が $\le k$ となったテストトリプルの割合です。例えば Hits@10&nbsp;=&nbsp;65% は、
      65% のテストトリプルで、モデルの上位10候補に正解が含まれていたことを意味します。</dd>
  </dl>

  <h3>学習</h3>
  <dl class="gloss">
    <dt id="gloss-lcwa">1-vs-all / KvsAll / LCWA 型の交差エントロピー</dt>
    <dd><strong>LCWA</strong> は Local Closed-World Assumption（局所閉世界仮説）の略です。ある $(h,r)$ に対し、
      既知の正解でないエンティティはすべて誤りとみなし、<em>すべての</em>エンティティを一度に候補とする softmax
      損失で学習します。
      $$ \mathcal{L}(h,r,t) = -\log \frac{\exp f(h,r,t)}{\sum_{t' \in \mathcal{E}} \exp f(h,r,t')} $$
      $\mathcal{E}$ は全エンティティの集合です。$|\mathcal{E}|$ が1つの softmax に収まるほど小さい場合にしか
      使えません。ここでは OpenBioLink の 180,992 エンティティに使用し、はるかに大きい RDF Portal データセット
      （例: 約8,400万エンティティの chembl）には使用していません。</dd>
    <dt id="gloss-negsamp">負例サンプリング</dt>
    <dd>すべてのエンティティのスコアを計算する代わりに、正解と、ランダムに抽出した少数の「負例」（誤りと仮定した
      エンティティ）だけのスコアを計算し、その小さな集合で同じ形の損失を計算します。
      $$ \mathcal{L}(h,r,t) = -\log \frac{\exp f(h,r,t)}{\exp f(h,r,t) + \sum_{t'_i \in \text{negatives}} \exp f(h,r,t'_i)} $$
      上記の LCWA 損失を使うには大きすぎるグラフに対する標準的な手法です。ここでは RDF Portal データセットに
      使用しています。</dd>
    <dt>エポック / バッチサイズ / 学習率（lr） / 重み減衰（weight decay）</dt>
    <dd><strong>エポック</strong>は、学習用トリプル全体を1回処理することです。<strong>バッチサイズ</strong>は、
      1回の勾配更新でまとめて処理するトリプルの数です。<strong>学習率</strong>は、各更新の幅を決めます。
      <strong>重み減衰</strong>は、埋め込みを0に近づけて過学習を抑える L2 ペナルティです。</dd>
    <dt id="gloss-earlystop">早期終了 / patience / チェックポイント</dt>
    <dd>学習を定期的に（<code>eval_every</code> エポックごとに）中断し、学習に使っていない検証用データで MRR を
      測定します。<strong>チェックポイント</strong>は、その時点のモデルの重みを保存したものです。検証 MRR が
      <code>patience</code> 回連続で改善しなければ学習を早期に終了し、最も成績の良かったチェックポイントを
      復元してから最終テストを行います。</dd>
  </dl>

  <h3>データの健全性</h3>
  <dl class="gloss">
    <dt id="gloss-split">80/10/10 分割</dt>
    <dd>全トリプルを、学習用（train）80%、検証用（valid）10%、テスト用（test）10% にランダムに分割します。</dd>
    <dt id="gloss-inductive">未知エンティティ対策（inductive-safety）の補正</dt>
    <dd>KGE モデルは、学習中に一度も現れなかったエンティティの埋め込みを持ちません。そのため、そのような
      エンティティを含む valid/test のトリプルは train に移します。これは標準的で避けられない補正であり、
      本プロジェクト独自の手順ではありません。</dd>
    <dt id="gloss-leakage">リーク / リーク除去</dt>
    <dd>古い KGE ベンチマークで広く知られている問題です（後述の WN18/FB15k の注記を参照）。テストトリプルの逆向きの
      トリプルや、まったく同じエンティティのペアを結ぶ別のリレーションが train に残っていると、モデルは一般的な
      規則を学習せず、エンティティのペアを照合するだけで「ずる」ができてしまいます。本プロジェクトの
      <code>random_clean</code> 分割では、そのような train トリプルを取り除きます。正確な規則は、後述の設定表に
      記載しています。</dd>
  </dl>

  <h3>システム / メモリ（後述の OOM 回避の節に関連）</h3>
  <dl class="gloss">
    <dt id="gloss-oom">OOM（out of memory、メモリ不足）</dt>
    <dd>GPU のメモリが不足し、学習プロセスが異常終了することを指します。chembl の約8,400万エンティティという規模
      （これまでにこのパイプラインで実行した最大の RDF Portal データセット）でこれをどう回避したかは、後述の
      「メモリ / OOM 回避のための設定」を参照してください。</dd>
    <dt id="gloss-sparse">疎勾配（sparse gradient）</dt>
    <dd>通常は、巨大な埋め込みテーブルの1行を更新するだけでも、テーブル<em>全体</em>の勾配とオプティマイザの状態に
      触れることになります。「疎な」埋め込みでは、そのバッチで実際に使った少数の行だけに触れます。行数が数千万に
      なるテーブルでは不可欠です。</dd>
    <dt id="gloss-adam">Adam / SparseAdam / 「モーメント」</dt>
    <dd>Adam オプティマイザは、パラメータ本体に加えて、パラメータごとに2つの移動平均（勾配とその二乗の
      「モーメント」）を保持します。そのため、メモリ使用量は元のパラメータの約3倍になります。
      <strong>SparseAdam</strong> は疎勾配に対応した版で、ここでは RDF Portal データセットのエンティティ
      テーブルに使用しています。</dd>
  </dl>
</section>
"""

MODELS_HTML = r"""
<h3>モデル</h3>
<table class="settings">
  <tr><th>実装</th><td>8つのモデルはすべて素の PyTorch でゼロから実装しています（<code>models.py</code>）。
    方式ごとに学習ループと評価器を1つずつ共有しているため、同じデータセット内では、すべての手法が文字どおり同一の
    手順で学習・評価されます。以下の式の $\mathbf{h}, \mathbf{r}, \mathbf{t}$ は、それぞれヘッドエンティティ、
    リレーション、テイルエンティティの（学習された）埋め込みベクトルです（用語集 &rarr; エンティティ、
    リレーション、トリプル、埋め込み を参照）。</td></tr>
  <tr><th>TransE</th><td>平行移動に基づくモデル: $f(h,r,t) = -\lVert \mathbf{h}+\mathbf{r}-\mathbf{t}
    \rVert$。正しいトリプルでは、テイルの埋め込みが「ヘッド + リレーション」の近くに来るはずだ、という考え方です。</td></tr>
  <tr><th>DistMult</th><td>双線形モデル。要素ごとの積の総和です: $f(h,r,t) = \langle
    \mathbf{h}, \mathbf{r}, \mathbf{t}\rangle = \sum_i h_i r_i t_i$。スコアが $h$ と $t$ について対称なので、
    非対称なリレーションを表現できません。以下のモデルはこの点を解決しています。</td></tr>
  <tr><th>ComplEx</th><td>DistMult に似ていますが、複素数値の埋め込みを使うことで非対称なリレーションも
    表現できます: $f(h,r,t) = \operatorname{Re}\!\left(\langle \mathbf{h}, \mathbf{r},
    \overline{\mathbf{t}} \rangle\right)$。$\overline{\mathbf{t}}$ は $\mathbf{t}$ の複素共役、
    $\operatorname{Re}(\cdot)$ は実部を表します。</td></tr>
  <tr><th>RotatE</th><td>各リレーションを、複素平面上でヘッドの埋め込みに適用する回転とみなします:
    $f(h,r,t) = -\lVert \mathbf{h}\circ \mathbf{r} - \mathbf{t}\rVert$。$\mathbf{r}$ は各次元で
    <strong>絶対値が1</strong>です（$|r_i| = 1$。つまり、変わるのは角度（位相）だけで大きさは変わらず、
    拡大縮小を伴わない純粋な回転です）。$\circ$ は要素ごとの複素数の積です。</td></tr>
  <tr><th>RESCAL</th><td>リレーションごとに学習した $d\times d$ 行列を使う、完全な双線形形式です
    （DistMult の $\mathbf{r}$ は対角成分のみ）: $f(h,r,t) = \mathbf{h}^\top M_r\,
    \mathbf{t}$。DistMult より表現力が高い一方、リレーションあたりのパラメータ数が大幅に増えます。</td></tr>
  <tr><th>ConvE</th><td>$[\mathbf{h}; \mathbf{r}]$ を小さな2次元の「画像」に並べ替え、
    <strong>conv2d</strong> 層に通します。画像分類器で使われる2次元畳み込みを、ヘッドとリレーションの埋め込みを
    混ぜ合わせるために転用したものです。その結果を埋め込み次元に射影し、各候補 $\mathbf{t}$ との内積を取ります。
    リレーション集合に明示的な逆リレーションを追加していないため、ここでは予測方向ごとに1つずつ、計2つの独立した
    畳み込みタワーで双方向に対応しています。</td></tr>
  <tr><th>DistMult-MoS / RESCAL-MoS</th><td>上記の DistMult/RESCAL のような単一の双線形スコア関数には、
    <strong>「ランクボトルネック」</strong>が内在します。生成できるスコアパターンの多様性が埋め込み次元で制限され、
    その結果、性質の異なるリレーションを多く含むグラフでは精度が頭打ちになります。KGE-MoS
    （"mixture of softmaxes"、<em>Breaking Rank Bottlenecks in Knowledge Graph Embeddings</em>,
    Nayyeri et al., arXiv:2506.22271）は、1つではなく $K$ 個の独立したスコア成分を混合することで、この問題を
    低コストで解決します。学習された<strong>ゲート</strong> $\pi_k$（そのクエリで各成分をどれだけ重視するかを
    決める小さなネットワーク）が、クエリごとに混合比を決めます:
    $$ P(t \mid h,r) = \sum_{k=1}^{K} \pi_k(\mathbf{h}_{h,r})\cdot
       \operatorname{softmax}\!\left(f_k(\mathbf{h}_{h,r})\, E^\top\right) $$
    成分数は $K=4$ で、$\mathbf{h}_{h,r}$ は $(h,r)$ に対する DistMult/RESCAL の隠れ状態、$E$ は全エンティティの
    埋め込み行列です。本ベンチマークでは、成分ごとの射影 $f_k$ を単一の共有線形層として実装しています。これは、
    論文の成分ごとの2層 MLP を、作業時間の制約から簡略化したものです（後述の「制限事項」を参照）。</td></tr>
  <tr><th>埋め込み次元</th><td>OpenBioLink: dim=200（前述の LibKGE の表など、KGE の文献で一般的な設定に
    合わせたもの）。RDF Portal データセット: dim=60（後述のメモリに関する注記を参照）。ComplEx/RotatE では、
    いずれの場合も dim を実部と虚部に半分ずつ割り当てます。</td></tr>
</table>
"""


def body(c):
    """Page body. `c` is the namespace of computed values built by make_report.render()."""
    return f"""  <h1>KGE フルスケール ベンチマーク</h1>
  <div class="subtitle">ヘッド/テイル予測 &mdash; フィルタ済み MRR / Hits@1 / Hits@5 / Hits@10。OpenBioLink と
  RDF Portal のどちらでも、すべての手法をデータセット全体（サブサンプリングなし）で実行しています。<br>
  生成日時: {c.generated_at}{f' &middot; rev {c.rev}' if c.rev else ''}</div>
  <div class="progress">OpenBioLink の完了した実行数: {c.ob_progress}
    &nbsp;|&nbsp; RDF Portal データセット: {c.n_datasets}件
    （完了した実行数の合計: {c.n_runs_done} / {c.n_runs_total}）</div>

  {GLOSSARY_HTML}

  <h2>OpenBioLink（全 180,992 エンティティ、<a href="#gloss-lcwa">全候補 1-vs-all</a> 方式）</h2>
  <p class="muted">指標の定義はすべて共通で、180,992 の全エンティティに対するフィルタ済みランキングです。
  「文献値 テイル MRR」は、LibKGE が公開している同モデルの OpenBioLink-HQ での値です（Ott et al.）。大まかな外部の
  参考値であり、完全に同条件の比較を保証するものではありません（ライブラリやハイパーパラメータが異なり、
  train/test の分割も異なる可能性があります）。</p>
  {c.ob_sections}

  <h2>RDF Portal データセット（フルスケール、<a href="#gloss-negsamp">負例サンプリング</a>方式）</h2>
  <p class="muted"><a href="https://rdfportal.org/pub/ntriples/">rdfportal.org</a> からダウンロードし、
  リポジトリのルートにある 00〜04 パイプラインで処理したデータセットごとに、1つの節を設けています
  （<code>00download.py</code> / <code>rdfportal_registry.py</code> を参照）。chembl は、このパイプラインの構築と
  検証に使った最初のフル実行です。以下の他のデータセットもすべて、変更を加えていない同一のパイプラインと実験グリッドで
  処理しています。
  <strong>これらの数値は、上の OpenBioLink の表と直接比較できません。</strong>
  候補集合の大きさ（全候補ではなくサンプリング）と学習の目的関数（完全な softmax ではなく負例サンプリング）が
  異なります。また、この規模では実行時間の制約があるため、最終的なテスト指標はテストセット全体ではなく、
  ランダムに抽出した {c.d3_cfg.get('test_subsample_size', 'N')} トリプルで計算しています（train_eval_ns.py を参照）。
  各データセットの節は、そのデータセット上で8つの手法を<strong>互いに</strong>比較するために使ってください。
  OpenBioLink の節や、ここにある別のデータセットとの比較には使えません（グラフも難易度も異なるためです）。</p>
  {c.rdf_index}
  {c.rdf_sections}

  <h2>実験設定の詳細</h2>

  <h3>タスクとデータセット</h3>
  <table class="settings">
    <tr><th>タスク</th><td>ヘッド予測（(?, r, t) が与えられたとき、全エンティティの中で正解のヘッドを順位付けする）と、
      テイル予測（(h, r, ?) が与えられたとき、全エンティティの中で正解のテイルを順位付けする）を、別々に
      評価します。</td></tr>
    <tr><th>OpenBioLink</th><td>生物医学分野のリンク予測ベンチマーク OpenBioLink「HQ」の全体です（180,992 エンティティ、
      28 リレーション、約456万トリプル）。<code>pykeen.datasets.OpenBioLink</code> で取得しています（pykeen は
      ダウンロードとパースにのみ使用し、pykeen のモデルや学習コードは本ベンチマークのどこにも使っていません）。
      pykeen の元の分割は使わず、train+valid+test を1つにまとめ直したうえで
      （<code>data_prep_openbiolink.py</code> を参照）、後述する本プロジェクトの random/random_clean の方法で
      再分割しています。これにより、RDF Portal データセットとまったく同じ分割コードを通ります。</td></tr>
    <tr><th>RDF Portal データセット</th><td>上の「RDF Portal データセット」の節にある各データセットは、
      <code>data03/&lt;name&gt;/*.tag.tsv</code> の 4〜6 列目にある<strong>すべての</strong>エッジです
      （node1 のテキスト / リレーションのテキスト / node2 のテキスト。つまり1行が1つの (ヘッド, リレーション, テイル)
      <a href="#gloss-triple">トリプル</a>で、上の OpenBioLink と同じ形です）。ハブのサンプリングや部分抽出は
      一切行っていません。元データは <a href="https://rdfportal.org/pub/ntriples/">rdfportal.org</a> で公開されている
      <strong>RDF</strong>（Resource Description Framework。リンクトデータで標準的に使われる、主語・述語・目的語の
      トリプル形式）のダンプで、このリポジトリの 00〜04 パイプラインでトリプル形式に変換しています
      （ダウンローダ/クローラはルートの <code>00download.py</code> を、全トリプルを一度にメモリへ読み込まずに語彙と
      分割を作る5段階のストリーミング処理は <code>data_prep_data03.py</code> を参照）。
      <strong>chembl</strong>（生理活性を持つ医薬品様分子とその標的の公開データベース。261,167,578 エッジ）は、
      このパイプラインで最初に実行したデータセットで、この設定の節では一貫して数値例として使っています。実際の
      エンティティ数・リレーション数・トリプル数は、各データセットの統計表を参照してください。</td></tr>
  </table>

  <h3>train/valid/test の分割方法</h3>
  <table class="settings">
    <tr><th>random</th><td>各データセットの全トリプルを、単純に<a href="#gloss-split">ランダムに 80/10/10 に分割</a>
      します。valid/test のトリプルのうち、ヘッド、リレーション、テイルのいずれかが train にまったく現れないものは、
      train に移します（OpenBioLink では変化がなくなるまで繰り返します。RDF Portal データセットでは貪欲に1回だけ
      処理しますが、非常に疎なのでこれで十分です。splits.py / data_prep_data03.py の stage4 を参照）。
      用語集 &rarr; <a href="#gloss-inductive">未知エンティティ対策の補正</a> も参照してください。</td></tr>
    <tr><th>random_clean（ランダム + リーク除去）</th><td>上とまったく同じランダムな 80/10/10 の割り当てから始め、
      train のトリプル (h, r, t) のうち、<em>ノードのペア</em> (h, t) が<strong>いずれかの</strong>向きで valid または
      test にも現れるものをすべて取り除きます。つまり、そのペアを同じ向きに結ぶリレーションも、逆向きに結ぶ
      リレーションも train から除かれます（用語集 &rarr; <a href="#gloss-leakage">リーク / リーク除去</a> を参照）。
      これは、WN18/FB15k（かつて標準的だった2つの KGE ベンチマークで、後にまさにこの形でテストの正解が漏れていると
      示されたもの。Toutanova &amp; Chen, 2015）で報告され、RotatE の論文でも再び取り上げられた、自明なリークの
      問題に対処するものです。縮小後の train にヘッド、リレーション、テイルのいずれかが現れなくなった valid/test の
      トリプルは、公平に評価できないため除外します。</td></tr>
  </table>

  {MODELS_HTML}

  <h3>学習の目的関数</h3>
  <table class="settings">
    <tr><th>OpenBioLink の方式</th><td><a href="#gloss-lcwa">1-vs-all（"KvsAll"/LCWA 型）の softmax
      交差エントロピー</a>（損失の式は上の用語集を参照）。学習トリプルごとに、テイル方向（全エンティティをテイルの候補と
      してスコアを計算し、正解のテイルを目標とする）とヘッド方向を独立に計算し、2つの損失を平均します。設定:
      dim={c.ob_cfg.get('dim', 'n/a')}, lr={c.ob_cfg.get('lr', 'n/a')},
      weight_decay={c.ob_cfg.get('weight_decay', 'n/a')}, batch_size={c.ob_cfg.get('batch_size', 'n/a')}
      （2つの MoS モデルのみ 1024。後述）。最大 {c.ob_cfg.get('epochs_max', 'n/a')} エポックで、
      <a href="#gloss-earlystop">早期終了</a>を使用します
      （patience={c.ob_cfg.get('patience', 'n/a')} チェックポイント、
      eval_every={c.ob_cfg.get('eval_every', 'n/a')} エポック）。検証 MRR が最良のチェックポイントを復元してから
      最終テスト評価を行います。</td></tr>
    <tr><th>RDF Portal データセットの方式</th><td><a href="#gloss-negsamp">負例サンプリングによる交差エントロピー</a>
      （損失の式は上の用語集を参照）。学習トリプルごとに、正解と {c.d3_cfg.get('num_neg', 'n/a')} 個のランダムな負例の
      スコアをまとめて計算し（この小さな集合だけで正規化した softmax）、両方向を独立に扱います。毎ステップ全エンティティの
      スコアを計算できない場合に使われる、1-vs-all softmax の標準的な近似です（train_eval_ns.py を参照）。設定:
      dim={c.d3_cfg.get('dim', 'n/a')}, lr={c.d3_cfg.get('lr', 'n/a')},
      batch_size={c.d3_cfg.get('batch_size', 'n/a')}、最大 {c.d3_cfg.get('epochs_max', 'n/a')} エポック、
      patience={c.d3_cfg.get('patience', 'n/a')} チェックポイント、eval_every={c.d3_cfg.get('eval_every', 'n/a')}
      エポック。</td></tr>
  </table>

  <h3>評価手順</h3>
  <table class="settings">
    <tr><th>OpenBioLink（全候補）</th><td>標準的な<a href="#gloss-filtered">フィルタ済みランキング</a>です。
      テストトリプル (h,r,t) に対し、(h,r,e)［テイル］または (e,r,t)［ヘッド］が train &cup; valid &cup; test に含まれる
      既知の正しいトリプルとなる<strong>他の</strong>エンティティ e をすべて、候補のスコア（全 180,992 エンティティ）から
      マスクしたうえで、正解のエンティティを順位付けします。</td></tr>
    <tr><th>RDF Portal データセット（サンプリング）</th><td>テストトリプルごとの候補は、正解のエンティティと
      {c.d3_cfg.get('num_eval_candidates', 'n/a')} 個のランダムなエンティティです（約8,400万の全エンティティに対する
      順位付けは計算量的に不可能です）。ランダムな候補のうち、同じクエリに対する別の既知の正解であるものはマスクします。
      全候補の手順を、この小さな候補集合に限定したものに相当します。これは近似であり、厳密な
      <a href="#gloss-filtered">フィルタ済みランキング</a>ではありません（train_eval_ns.py のモジュール docstring を
      参照）。</td></tr>
    <tr><th>順位と指標（共通）</th><td><a href="#gloss-rank">順位</a>、<a href="#gloss-mrr">MRR</a>、
      <a href="#gloss-hits">Hits@k</a>（ここでは k &isin; {{1, 5, 10}}）の正確な定義は、上の用語集を参照して
      ください。</td></tr>
  </table>

  <h3 id="oom-section">メモリ / <a href="#gloss-oom">OOM</a> 回避のための設定（同じ実験グリッドの最初のフルスケール実行
    から引き継いだもの）</h3>
  <ul>
    <li><strong>chembl の約8,400万エンティティ</strong>（これまでにこのパイプラインで実行した最大の RDF Portal
      データセット）では、密な埋め込みテーブルと通常の Adam を使うと、dim=200 でも約270GB の GPU メモリが必要に
      なります（パラメータ + 勾配 + Adam の2つの「モーメント」で、それぞれ エンティティ数&times;dim。用語集 &rarr;
      <a href="#gloss-adam">Adam / SparseAdam</a> を参照）。対策: 大きなエンティティ埋め込みテーブルには PyTorch の
      <a href="#gloss-sparse">疎勾配</a>（<code>nn.Embedding(sparse=True)</code>）を使い、
      <code>torch.optim.SparseAdam</code> で更新します。リレーションのテーブルと密な部分層（ConvE の畳み込みタワー、
      MoS のゲート/射影）は通常の Adam のままです（<code>train_eval_ns.py</code> の <code>make_optimizers()</code> を
      参照）。dim=60/batch_size=8192/num_neg=50 での全8モデル中の実測ピークは約62GB で、これが RDF Portal
      データセットで OpenBioLink の dim=200 ではなく dim=60 を使っている理由です。</li>
    <li><strong>DistMult-MoS/RESCAL-MoS は、各候補のスコアを K=4 回計算します</strong>（方向ごとのテンソルが
      (batch, num_candidates) ではなく (batch, K, num_candidates) になります）。そのため、同じバッチサイズでは、
      アクティベーションのピークメモリが他のモデルの約4倍になります。対策: OpenBioLink では、この2つのモデルの
      バッチサイズを他のモデルの4分の1にしています（run_openbiolink.py の <code>MOS_BATCH_SIZE</code>）。RDF Portal
      データセットでは、1行ごとにサンプリングした候補のスコア計算がもともと十分に小さい
      （num_eval_candidates={c.d3_cfg.get('num_eval_candidates', 'n/a')}。OpenBioLink は 180,992）ため、
      この対策は不要です。</li>
    <li><strong>最良チェックポイントの保存時に、使用中の GPU テンソルをその場で複製していました</strong>
      （<code>{{k: v.detach().clone() for k, v in model.state_dict().items()}}</code>）。元と複製が同時に存在するため、
      一時的にエンティティテーブルの2倍のメモリが必要になり、テーブルだけで数十GBになると確保できません。対策:
      チェックポイントをホスト側の RAM に退避します（<code>.clone()</code> ではなく <code>.cpu()</code>）。その後
      <code>load_state_dict()</code> が使用中の GPU パラメータへ直接書き戻すため、GPU のピークは増えません。
      train_eval.py と train_eval_ns.py の両方で採用しています。</li>
    <li><strong>長時間動作するグリッド実行プロセスでの予約メモリの増大</strong>: PyTorch の
      <abbr title="CUDA: NVIDIA の GPU 計算基盤。ここではすべての GPU 計算に PyTorch の CUDA バックエンドを通じて使用。">CUDA</abbr>
      キャッシュアロケータは、完了した組み合わせで解放されたアクティベーションを OS に返さず、予約したまま保持します。
      そのため、多数のモデルを1つのプロセスで実行すると、予約の蓄積だけが原因で、後の特に問題のない組み合わせで
      <a href="#gloss-oom">OOM</a> になることがあります。対策: 両方の学習コードの <code>run()</code> 関数で、組み合わせが
      終わるたびに <code>torch.cuda.empty_cache()</code> を呼びます。</li>
    <li><strong>RDF Portal の各データセットのデータ一式</strong>（train/valid/test のテンソルと、既知の正解をフィルタする
      ための辞書）は、この規模では構築に数分かかります。そのため、モデルごとに読み直さず、(データセット, 分割) ごとに
      1回だけ読み込み、その分割で実行する8モデルすべてで再利用します（<code>run_data03.py</code> /
      <code>load_dataset_bundle()</code>）。</li>
  </ul>

  <h3>ハードウェアとソフトウェア</h3>
  <table class="settings">
    <tr><th>GPU</th><td>{c.gpu_count} &times; {c.gpu_name}</td></tr>
    <tr><th>CPU / ホスト</th><td>{c.cpu}、論理コア数 {c.cpu_count}</td></tr>
    <tr><th>ソフトウェア</th><td>Python {c.python_version}、PyTorch {c.torch_version}
      （<abbr title="CUDA: NVIDIA の GPU 計算基盤。ここではすべての GPU 計算に PyTorch の CUDA バックエンドを通じて使用。">CUDA</abbr>
      {c.cuda_version}）、pykeen（OpenBioLink のダウンロードとパースのみ。上の「タスクとデータセット」を参照）</td></tr>
  </table>

  <h3>制限事項</h3>
  <ul>
    <li>(データセット, 分割, モデル) の組み合わせごとに、1つのシードで1回だけ実行しています。シード間の信頼区間や分散は
      ありません。</li>
    <li>ハイパーパラメータ（dim、学習率、バッチサイズ、最大エポック数）は、モデルごとに調整せず、同じデータセット内の
      8モデルすべてで共通にしています。1つの手順の下で条件を揃えて比較するための意図的な設計であり、各モデルの元論文にある
      調整済みの数値と絶対値を比較すべきではありません。</li>
    <li>RDF Portal データセットの評価はサンプリングによる近似で（上記参照）、厳密なフィルタ済みランキングではありません。
      OpenBioLink の評価は厳密です。そのため、データの内容にかかわらず、両者の数値は同じ尺度にありません。</li>
    <li>DistMult-MoS / RESCAL-MoS では、KGE-MoS の論文にある成分ごとの2層 MLP の代わりに、簡略化した1層の線形層を
      f_k に使っています（上の「モデル」を参照）。</li>
  </ul>
"""
