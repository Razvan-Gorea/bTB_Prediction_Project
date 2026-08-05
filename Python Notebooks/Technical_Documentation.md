# Comparing GNN Architectures for bTB Prediction — Technical Documentation

**Project:** Predicting bovine TB (bTB) reactors in Irish cattle herds using the movement network
**Authors:** Razvan Gorea, Adityatanaji Dhayagude — DCU School of Computing
**Source:** grounded in a complete read of `bTB_GNN_Architecture_Comparison_MainNotebook.ipynb` (46 code cells), `bTB_GNN_Architecture_Comparison_v3.ipynb` (grid search, 63 cells), `10_build_duckdb.py`, and `EDA_bTB_Dataset.ipynb`, cross-referenced against the practicum paper. Every code excerpt below is copied or lightly trimmed from the actual source, not paraphrased from memory.

---

## Table of Contents

1. [Overview](#1-overview)
2. [How the Graph Is Represented](#2-how-the-graph-is-represented)
3. [Masks — Train, Validation, and Test](#3-masks--train-validation-and-test)
4. [How Training Actually Runs](#4-how-training-actually-runs)
5. [How Predictions Are Actually Made](#5-how-predictions-are-actually-made)
6. [The Evaluation Year — How 2021→2022 Is Actually Used](#6-the-evaluation-year--how-20212022-is-actually-used)
7. [Direct Answer: Do Test Years Use 5-Fold CV and Weighted Loss?](#7-direct-answer-do-test-years-use-5-fold-cv-and-weighted-loss)
8. [How the Testing Years Are Actually Used](#8-how-the-testing-years-are-actually-used)
9. [Data Sources & Database Schema](#9-data-sources--database-schema)
10. [Feature Preparation](#10-feature-preparation)
11. [Model Architectures](#11-model-architectures)
12. [Cost Function](#12-cost-function)
13. [Hyperparameters](#13-hyperparameters)
14. [Hyperparameter Tuning — Grid Search (v3 Experiment)](#14-hyperparameter-tuning--grid-search-v3-experiment)
15. [Metrics Explained](#15-metrics-explained)
16. [Results](#16-results)
17. [SMOTE Ablation Experiment](#17-smote-ablation-experiment)
18. [Comparison with Prior Work](#18-comparison-with-prior-work)
19. [Design Decision Justifications](#19-design-decision-justifications)
20. [Limitations](#20-limitations)
21. [Future Work](#21-future-work)
22. [Reproducibility Notes](#22-reproducibility-notes)

---

## 1. Overview

Five models are compared under an identical, leakage-controlled, forward-holdout protocol to test whether the Irish cattle movement network carries predictive signal for herd-level bTB breakdowns beyond herd-level tabular features alone:

- **LR** and **RF** — tabular baselines, herd features only
- **GraphSAGE**, **GCN**, **GAT** — graph neural networks that additionally see each herd's trading partners

All five models are trained inside one notebook, `bTB_GNN_Architecture_Comparison_MainNotebook.ipynb`, structured as six sequential blocks:

| Block | Content |
|---|---|
| Setup | Imports, device selection, constants (`TRAIN_PAIRS`, `VAL_PAIR`, `TEST_PAIRS`, `K_FOLDS`, `DROP_FEATURES`) |
| Section 1 | Shared helper functions (`tune_threshold`, `evaluate`, `plot_cm`, `fold_masks`, `summarize_folds`, `pos_class_shap`) |
| Section 2 | Data loading from DuckDB (`load_raw`, `raw_cache`) |
| Section 3 / 3b | Global normalisation statistics + multicollinearity check (correlation heatmap, VIF) |
| Section — graph build | `build_graph()`, constructing every year's `Data` object |
| Block A–E | LR, RF, GraphSAGE, GCN, GAT — each trained, evaluated, and plotted |
| Final Comparison | Pooled results table, bar charts, ROC curves — test years, then train years separately |
| Block F | SMOTE ablation on the best model |

Sections 2–8 below walk through the mechanics that don't show up from a metrics table alone — what a graph object actually contains, what a "mask" is, what happens on every training epoch, and precisely what does and doesn't happen at each evaluation stage.

---

## 2. How the Graph Is Represented

Each year-pair becomes one `torch_geometric.data.Data` object, built by `build_graph(feat_yr, label_yr, stratify_split)`:

```python
g = Data(x=torch.tensor(X, dtype=torch.float), edge_index=ei, edge_attr=ea, y=y)
```

| Attribute | Type / shape | What it holds |
|---|---|---|
| `g.x` | `FloatTensor [N, 18]` | Normalised feature matrix — one row per node |
| `g.edge_index` | `LongTensor [2, E]` | `[source_indices, destination_indices]` — one column per directed edge |
| `g.edge_attr` | `FloatTensor [E, 1]` | `edge_weight` for each edge, as a column vector |
| `g.y` | `LongTensor [N]` | Label per node: `0` (clear), `1` (breakdown), or `-1` (unlabeled sentinel) |
| `g.fold_id` | `LongTensor [N]` (train pairs only) | Which of `K_FOLDS=5` stratified folds a labelled node belongs to, or `-1` if unlabeled |
| `g.test_mask` | `BoolTensor [N]` (val/test pairs only) | `True` for every node with a real label |

### 2.1 Building the node universe (`h2i`)

```python
ah  = sorted(set(nf['herd_id']) | set(lf['herd_id']) | set(ef.get('source',[])) | set(ef.get('destination',[])))
h2i = {h: i for i, h in enumerate(ah)}
N   = len(h2i)
```

`N` is a **union**, not just "herds with a feature row": every herd ID appearing in the features table (`nf`), the labels table (`lf`), or as a movement source/destination (`ef`) gets a slot. A herd that only ever appears as someone else's trading partner — with no composition record of its own that year — still gets a node, with a zero-filled (then globally normalised) feature row:

```python
X = np.zeros((N, len(fc)), dtype=np.float32)
for _, row in nf.iterrows():
    if row['herd_id'] in h2i:
        X[h2i[row['herd_id']]] = row[fc].values.astype(np.float32)
X = (X - GLOBAL_MEAN) / GLOBAL_STD
```

Note the order: the zero-fill happens on the raw `X` matrix *before* the `(X - GLOBAL_MEAN) / GLOBAL_STD` normalisation is applied — so an edge-only herd's feature row isn't literally all zeros after normalisation; it becomes `-GLOBAL_MEAN / GLOBAL_STD` for every column (the normalised representation of "zero" on the raw scale), which is a specific, non-trivial vector, not a neutral placeholder. Concretely, for 2016→2017: 110,477 herds have an actual feature row, but the graph has **185,199 total nodes** once edge-only herds are folded in.

### 2.2 Building the edges

```python
ve = ef[ef['source'].isin(h2i) & ef['destination'].isin(h2i)] if not ef.empty else ef
if not ve.empty:
    ei = torch.tensor(np.array([ve['source'].map(h2i).values, ve['destination'].map(h2i).values]), dtype=torch.long)
    ea = torch.tensor(ve['edge_weight'].values, dtype=torch.float).unsqueeze(1)
else:
    ei = torch.zeros((2,0), dtype=torch.long)
    ea = torch.zeros((0,1), dtype=torch.float)
```

There's no `to_undirected()` call anywhere. A trade from herd A to herd B produces exactly one column in `edge_index` (A's index → B's index) — never the reverse — so PyTorch Geometric's default `source_to_target` message flow means B accumulates a message from A, but A never accumulates one from B on account of that same trade. (The one deliberate exception to this rule is SMOTE's synthetic edges — see §17.2.) The `ve['source'].isin(h2i) & ve['destination'].isin(h2i)` filter is a defensive check — in practice every edge endpoint should already be in `h2i` by construction (`ah` is built from the union that includes edge endpoints), but this guards against any edge whose endpoint didn't survive an earlier filtering step.

### 2.3 Building the labels

```python
y = torch.full((N,), -1, dtype=torch.long)
for _, row in lf.iterrows():
    if row['herd_id'] in h2i:
        y[h2i[row['herd_id']]] = int(row['label'])
```

`-1` is the default for every node; it's overwritten only where `vw_labels` provides a real `0`/`1`. This sentinel is what lets every later masking operation (§3) distinguish "no label to train or score on" from an actual negative class.

### 2.4 The graphs dictionary

```python
graphs = {}
for pair in TRAIN_PAIRS + [VAL_PAIR] + TEST_PAIRS:
    g = build_graph(*pair, stratify_split=(pair in TRAIN_PAIRS))
    if g: graphs[pair] = g
```

Six graphs total, built once, kept in memory for the rest of the notebook: three training-year graphs (with `fold_id`), the validation graph, and two test graphs (both with `test_mask` instead). Every block in the notebook — LR, RF, and all three GNNs — reads from this same `graphs` dict; nothing rebuilds a graph mid-experiment.

---

## 3. Masks — Train, Validation, and Test

A **mask** is a boolean tensor of length `N` — one entry per node in the graph — used to select which rows of an `[N, ...]` tensor to look at. `some_tensor[mask]` returns only the rows where `mask` is `True`. That's the entire mechanism; there's no separate masked data structure, no re-indexing, no copy of the graph.

### 3.1 `fold_id` — built once, at graph-construction time, for training-year graphs only

```python
if stratify_split:
    lab = (y != -1).nonzero(as_tuple=True)[0].numpy()          # indices of labelled nodes only
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    fold_id = torch.full((N,), -1, dtype=torch.long)             # unlabeled nodes stay -1
    for k, (_, val_idx) in enumerate(skf.split(lab, y[lab].numpy())):
        fold_id[lab[val_idx]] = k
    g.fold_id = fold_id
```

`g.fold_id` is a per-node integer tensor, same length as `g.x` and `g.y`: `-1` for any node with no label, `0`–`4` for which of the 5 stratified folds a labelled node belongs to. Stratification preserves the positive-class proportion across all 5 folds despite the ~5–8% base rate (see the standalone discussion of what "stratified" means and why it matters at this imbalance level — the short version: an unstratified split risks a fold with very few positives, which would make the in-fold validation loss below a noisy, unreliable early-stopping signal).

### 3.2 `fold_masks()` — turning `fold_id` into train/validation booleans for a given fold

```python
def fold_masks(g, fold):
    """Train/val boolean masks for one k-fold split of a training-year graph's labelled nodes.
    Nodes with fold_id==K_FOLDS are SMOTE-synthetic nodes — always included in training."""
    val_mask   = g.fold_id == fold
    train_mask = ((g.fold_id != fold) & (g.fold_id != -1)) | (g.fold_id == K_FOLDS)
    return train_mask, val_mask
```

For a given `fold` (0–4): `val_mask` is `True` exactly for the labelled nodes assigned to that fold; `train_mask` is `True` for every other labelled node. The `(g.fold_id == K_FOLDS)` clause is a reserved value (`5`, since folds are 0–4) — it's how SMOTE-synthetic nodes are always forced into training and never into validation (§17.2).

**This "validation" is entirely internal to one training year.** It exists only to drive early stopping and the learning-rate scheduler while fitting that year's weights — it never touches threshold selection and it is *not* the 2021→2022 validation year (§6). Two different things are both called "validation" in this pipeline, and keeping them apart matters:

| | `val_mask` (in-fold) | `VAL_PAIR` = 2021→2022 (external) |
|---|---|---|
| Scope | A slice of *this training year's* labelled nodes | An entirely separate year, never used in training |
| Purpose | Early stopping / LR scheduling while fitting weights | Youden's J threshold selection, once, after all training is done |
| Touches gradients? | Indirectly — its loss informs early stopping, but no `.backward()` call ever includes it | Never |
| Re-computed per fold? | Yes, redrawn every training year via `fold_id` | No — same fixed graph and mask for every fold |
| Also used by grid search (§14)? | Yes — hyperparameter selection uses this exact in-fold split, on fold 0 only | No — grid search never touches the external validation year either |

### 3.3 `test_mask` — built for validation/test-year graphs

```python
else:
    lab_mask = torch.zeros(N, dtype=torch.bool)
    lab_mask[(y != -1).nonzero(as_tuple=True)[0]] = True
    g.test_mask = lab_mask
```

`g.test_mask` is just "every node in this graph that has a real label" — no fold structure at all, because these years are never used for weight-fitting.

### 3.4 Are the folds stratified? What does that mean?

Yes — `StratifiedKFold` (§3.1), not the plain `KFold`. **Stratified** means each of the 5 folds is constructed so it preserves roughly the same *proportion* of positive-to-negative labels as the full labelled set, not just the same total *count* of nodes. A plain random `KFold` only guarantees folds of equal size; it says nothing about how the positives happen to land — by chance one fold could end up 3% positive and another 8% positive purely from the luck of the draw.

At this dataset's ~17–18:1 negative-to-positive ratio, that's a real risk, not a theoretical one, in two places specifically:

- The in-fold `val_mask` drives early stopping and the LR scheduler *every epoch*. A fold with very few positives would give a high-variance, unreliable validation-loss signal.
- Cross-fold variance in the reported mean±std results (§16) would become partly an artifact of "which fold got unlucky with its positive count," rather than a genuine measure of model stability.

Two details worth being precise about:
1. Stratification only happens over **labelled nodes** — unlabeled/edge-only nodes are excluded entirely and sit at `fold_id = -1` forever.
2. It's **redrawn independently for every training year** — 2016→17, 2017→18, and 2018→19 each get their own fresh `StratifiedKFold` call, with `random_state=42` fixed for reproducibility of the split itself. A herd in fold 2 in one training year could easily be in fold 4 the next; fold membership is not carried across years, only the model weights are (§4).

---

## 4. How Training Actually Runs

The full loop is `train_gnn_sequential(ModelClass, model_name, color, fold, epochs_per_year=100, patience=25)`. Walking through what happens for one fold, one architecture:

```python
in_ch = graphs[TRAIN_PAIRS[0]].x.shape[1]
model = ModelClass(in_ch).to(DEVICE)

for pair in TRAIN_PAIRS:                          # (2016,17) → (2017,18) → (2018,19), in order
    g = graphs.get(pair)
    if g is None: continue
    gd = g.to(DEVICE)
    train_mask, val_mask = fold_masks(gd, fold)      # this year's labelled nodes, split by fold_id
    n_pos = int((gd.y[train_mask] == 1).sum())
    n_neg = int((gd.y[train_mask] == 0).sum())
    pw    = n_neg / max(n_pos, 1)                    # w_pos, recomputed fresh every year
    cw    = torch.tensor([1.0, pw], dtype=torch.float).to(DEVICE)
    crit  = nn.CrossEntropyLoss(weight=cw)

    opt   = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)   # fresh optimiser
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=10)
    bvl, bs, pat = float('inf'), None, 0

    for ep in range(1, epochs_per_year+1):
        model.train(); opt.zero_grad()
        o = model(gd.x, gd.edge_index, gd.edge_attr)   # forward pass over the WHOLE graph, all N nodes
        loss = crit(o[train_mask], gd.y[train_mask])    # loss computed on labelled-training rows only
        loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            o  = model(gd.x, gd.edge_index, gd.edge_attr)
            vl = crit(o[val_mask], gd.y[val_mask]).item()   # in-fold validation loss
        sched.step(vl)

        if ep % 10 == 0 or ep == 1:
            print(f"    ep {ep:>3}/{epochs_per_year}  val_loss={vl:.4f}  patience={pat}/{patience}", end='\r')
        if vl < bvl:
            bvl, bs, pat = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            pat += 1
        if pat >= patience:
            break

    if bs: model.load_state_dict(bs)          # reload this year's best checkpoint before continuing
    print(f"  Trained on {pair[0]}->{pair[1]}: {ep} epochs, best_val_loss={bvl:.4f}  "
          f"(TB+ train: {n_pos:,}, ratio 1:{n_neg//max(n_pos,1)})")
    del gd; gc.collect()
    if DEVICE.type == 'mps': torch.mps.empty_cache()
```

**The critical detail this reveals: the model is called on the entire graph — all `N` nodes, labelled and unlabeled alike — on every single forward pass, every epoch.** Masking happens *after* the forward pass, purely to select which output rows are allowed to contribute to the loss. An unlabeled or edge-only herd still takes part in message passing (its feature vector and its edges still shape its neighbours' embeddings via the aggregation step), but no gradient ever originates from its own output row, because it's never selected by `train_mask`. This is standard **transductive** GNN training — the model always sees the full structure; only the supervision signal is sparse.

**Three things happen exactly once per training year, not once total:**
1. `n_pos` / `n_neg` / `pw` are recomputed from that year's `train_mask` — so the loss weight tracks that year's actual class balance (§12).
2. A brand-new `Adam` optimiser is created — momentum is discarded, but `model.load_state_dict()` at the end of the previous year means the *weights* carry forward untouched.
3. `ReduceLROnPlateau` is likewise reset fresh, tied to the new optimiser.

**Memory management between years:** each training-year graph is explicitly moved back off the GPU/MPS device (`del gd; gc.collect()`, plus `torch.mps.empty_cache()` on Apple Silicon) after that year's training finishes, before the next year's graph is loaded on. This is a practical necessity given three separate ~100K–600K-edge graphs are cycled through per fold, not a modelling decision — but it does mean only one training-year graph is ever resident on-device at a time.

After all three training years, the model — one instance, having now been sequentially fit on 2016→17, then 2017→18, then 2018→19 — moves on to threshold tuning and evaluation (§5). This whole `train_gnn_sequential` call happens **5 times per architecture** — once per fold — via `run_gnn_kfold()`:

```python
def run_gnn_kfold(ModelClass, model_name, color, k_folds=K_FOLDS):
    fold_results = {pair: [] for pair in TEST_PAIRS}
    fold_train_results = {pair: [] for pair in TRAIN_PAIRS}
    for fold in range(k_folds):
        _, results, train_results, _ = train_gnn_sequential(ModelClass, model_name, color, fold)
        for pair in TEST_PAIRS:
            fold_results[pair].append(results[pair])
        for pair in TRAIN_PAIRS:
            fold_train_results[pair].append(train_results[pair])
    test_summary  = summarize_folds(fold_results, model_name)
    train_summary = summarize_folds(fold_train_results, f'{model_name} (train)')
    return test_summary, train_summary
```

producing 5 independently-trained models per GNN architecture — 15 GNN models total across GraphSAGE, GCN, and GAT.

---

## 5. How Predictions Are Actually Made

Once one fold's sequential training finishes, the *same* trained model (no further weight updates) is used for threshold tuning and then evaluation, in that order:

### 5.1 Threshold tuning — once, on 2021→2022

```python
model.eval()
gv = graphs[VAL_PAIR].to(DEVICE)                              # the (2021, 2022) graph — never trained on
with torch.no_grad():
    vprob = F.softmax(model(gv.x, gv.edge_index, gv.edge_attr), dim=1)[:, 1]
vgt       = gv.y[gv.test_mask].cpu().numpy()
vp        = vprob[gv.test_mask].cpu().numpy()
gnn_thresh = tune_threshold(vp, vgt)                            # Youden's J over 99 candidate thresholds
```

One more full-graph forward pass, this time on the validation-year graph. `test_mask` selects the labelled rows; `tune_threshold` sweeps 99 thresholds from 0.01 to 0.99 and picks whichever maximises sensitivity + specificity − 1. **No weight update happens here at all** — this is pure inference, used only to fix a single number, `gnn_thresh`, that will be reused for both test years. Full detail on this step lives in §6.

### 5.2 Scoring the test years

```python
for pair in TEST_PAIRS:                                        # (2022,23), then (2023,24)
    gt_ = graphs[pair].to(DEVICE)
    with torch.no_grad():
        prob = F.softmax(model(gt_.x, gt_.edge_index, gt_.edge_attr), dim=1)[:, 1]
    y_ts = gt_.y[gt_.test_mask].cpu().numpy()
    p_ts = prob[gt_.test_mask].cpu().numpy()
    results[pair] = evaluate(label, p_ts, y_ts, gnn_thresh, color)
```

Exactly the same pattern: one full-graph forward pass per test year, `test_mask` selects the labelled rows, softmax turns the two logits into a TB+ probability, and `evaluate()` compares that probability against the *already-fixed* `gnn_thresh` to get a binary prediction and compute every metric (§15). Each test year is scored **once** by this fold's model — there's no retraining, no re-tuning, nothing adaptive at this stage. Full detail on aggregating this across folds and years lives in §8.

### 5.3 The full prediction chain, end to end

```
forward(x, edge_index, edge_attr)   →  raw logits, shape [N, 2]
softmax(logits, dim=1)[:, 1]        →  P(bTB+), shape [N]
test_mask[...]                       →  keep only labelled nodes' probabilities
probability ≥ gnn_thresh ?           →  binary prediction
```

The model **never outputs a 0/1 label directly** — every reported number in every results table is derived from this same probability-then-threshold chain, using a threshold that was frozen back in §5.1 and never touched again.

### 5.4 `evaluate()` — what actually gets computed

```python
def evaluate(name, probs, gt, thresh, color='steelblue'):
    pred  = (probs >= thresh).astype(int)
    cm    = confusion_matrix(gt, pred)
    tn, fp, fn, tp = cm.ravel()
    auc   = roc_auc_score(gt, probs)
    ap    = average_precision_score(gt, probs)
    sens  = tp/(tp+fn) if (tp+fn) > 0 else 0
    spec  = tn/(tn+fp) if (tn+fp) > 0 else 0
    f1    = 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) > 0 else 0
    f2    = 5*tp/(5*tp+4*fn+fp) if (5*tp+4*fn+fp) > 0 else 0
    return {'name': name, 'auc': auc, 'ap': ap, 'sens': sens, 'spec': spec,
            'f1': f1, 'f2': f2, 'thresh': thresh, 'cm': cm, 'probs': probs, 'gt': gt}
```

Every downstream table, plot, and comparison in this project traces back to a call to this one function. Note `auc` and `ap` (PR-AUC) are computed directly from `probs` — they never depend on `thresh` at all, since ROC-AUC and PR-AUC are threshold-independent by construction (§15). Only `pred`, and everything derived from the confusion matrix (`sens`, `spec`, `f1`, `f2`), depends on where `thresh` was set.

---

## 6. The Evaluation Year — How 2021→2022 Is Actually Used

The validation year, `VAL_PAIR = (2021, 2022)`, has a narrow, specific job: it exists **only** to pick a decision threshold, once, after training is completely finished.

### 6.1 How the evaluation-year graph is built

`build_graph((2021,2022), stratify_split=False)` runs exactly the same construction as any other year (§2) — same `h2i` node union, same feature normalisation using `GLOBAL_MEAN`/`GLOBAL_STD` from the *training* years, same directed `edge_index`/`edge_weight` — but because `stratify_split=False`, it gets **no `fold_id`**. Instead it gets the flat `test_mask` from §3.3: every node with a real label, no fold structure at all.

```python
g_val = graphs[VAL_PAIR]
```

This one graph object is built once and reused, unmodified, by every fold and every architecture — it is never rebuilt, re-split, or touched differently between folds. At 109,166 herds with feature rows and 640,850 edges (the busiest of any single year-pair in this project — busier even than either test year), it's also the largest graph in the pipeline.

### 6.2 What it's used for: threshold tuning, and only threshold tuning

For each GNN fold, after all three training years have been fit sequentially (§4), the trained model runs one inference pass over this graph (full code in §5.1). `tune_threshold()` sweeps 99 candidate thresholds (0.01 to 0.99) and returns whichever maximises Youden's J (sensitivity + specificity − 1):

```python
def tune_threshold(probs, gt):
    """Youden's J = max(Sensitivity + Specificity - 1) over val predictions."""
    best_t, best_j = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, 99):
        pt = (probs >= t).astype(int)
        if len(np.unique(pt)) < 2: continue
        tn_, fp_, fn_, tp_ = confusion_matrix(gt, pt).ravel()
        j = tp_/(tp_+fn_) + tn_/(tn_+fp_) - 1
        if j > best_j: best_j, best_t = j, t
    return best_t
```

The `if len(np.unique(pt)) < 2: continue` guard skips any threshold so extreme that every prediction collapses to one class (e.g. a threshold of 0.99 might classify literally everyone as "clear," making sensitivity undefined) — those degenerate thresholds are simply excluded from the search rather than crashing on a divide-by-zero. That single number, `gnn_thresh`, is the *only* thing that survives this step — the probabilities themselves are discarded once the threshold is chosen. **No gradient, no `.backward()`, no optimiser step ever touches this graph.** It is pure, read-only inference.

For LR and RF, the pattern is the same in spirit but built once outside the fold loop and reused across folds:

```python
X_VAL = g_val.x.numpy()[g_val.test_mask.numpy()]
y_VAL = g_val.y.numpy()[g_val.test_mask.numpy()]
```

Each fold's freshly-fit LR/RF model then calls `.predict_proba()` on this same fixed `X_VAL`, and `tune_threshold()` picks that fold's threshold the same way.

### 6.3 Why the threshold is tuned here and nowhere else

The whole point of the forward-holdout design (rationale in §19) is that the two test years must never influence any modelling decision — not weights, not architecture choice, not the decision threshold. 2021→2022 is deliberately positioned *between* the training years and the test years for exactly this reason: it's recent enough to be a realistic stand-in for "the future," but it's a year the model never trains on and never gets scored against for the headline results. Tuning the threshold here, once, and then freezing it before either test year is touched is what keeps the test years' numbers honest — nothing about `gnn_thresh` was chosen with foreknowledge of 2022–2024's outcomes.

### 6.4 Usage count

Per architecture, the evaluation-year graph is used **once per fold** — 5 times for LR, 5 for RF, 5 for GraphSAGE, 5 for GCN, 5 for GAT (25 total uses across the main run), plus once more per fold for whichever architecture gets the SMOTE ablation (§17) — always for the same purpose (fixing that fold's threshold), never twice for anything else. It is never used to compute a loss, never appears in any results table, and never contributes a single reported metric itself; it only ever produces the one number that every subsequent test-year prediction is compared against.

### 6.5 How this differs from the other two things called "validation"

| | In-fold `val_mask` (§3.2) | Evaluation year — 2021→2022 (this section) | Test years — 2022–24 |
|---|---|---|---|
| Which graph | A slice of *each training year's own* graph | Its own dedicated graph, built once | Their own dedicated graphs, built once each |
| Has `fold_id`? | Yes — this *is* the fold split | No — flat `test_mask` only | No — flat `test_mask` only |
| Used for | Early stopping / LR scheduling, every epoch | Threshold selection, once, after training | Final scoring, once, at the frozen threshold |
| Touches gradients? | Indirectly informs early stopping, never backpropagated | Never | Never |
| Appears in results tables? | No | No | Yes — this is what §16 reports |

---

## 7. Direct Answer: Do Test Years Use 5-Fold CV and Weighted Loss?

**No, on both counts — and this is worth being precise about, since it's easy to assume otherwise:**

- **5-fold CV applies only to the three training years.** `fold_id` and `fold_masks()` only exist on `TRAIN_PAIRS` graphs. The validation year (2021→2022) and both test years (2022→23, 2023→24) are built with `stratify_split=False` — they get a flat `test_mask` (every labelled node), never a fold split. What *does* happen five times is that these fixed year-graphs each get scored by **five different already-trained models** (one per fold) — the fold structure lives entirely on the training side; the test data itself is never partitioned.
- **Weighted cross-entropy is a training-time loss function, never computed on validation or test years.** `CrossEntropyLoss(weight=cw)` is only ever called inside the epoch loop, on `train_mask` and in-fold `val_mask` rows of a *training-year* graph. Evaluating the validation year or either test year involves no loss computation at all — just `softmax` → probability → threshold comparison → metrics (AUC, PR-AUC, sensitivity, etc.), none of which require or use a loss function.
- The one nuance: the in-fold `val_mask` (§3.2) *does* have a weighted-CE loss computed on it every epoch — but that's a slice of the *training year's own* labelled nodes, used purely for early stopping and the LR scheduler. It is not the external 2021→2022 validation year, and it plays no role in threshold selection or final scoring.

---

## 8. How the Testing Years Are Actually Used

The two test years — `TEST_PAIRS = [(2022,2023), (2023,2024)]` — are the only years whose numbers ever appear as this project's headline results (§16). Four separate layers stack on top of each other by the time a single number like "GCN: AUC 0.854" reaches a results table.

### 8.1 How each test-year graph is built

Exactly like the evaluation year (§6.1): `build_graph((2022,2023), stratify_split=False)` and `build_graph((2023,2024), stratify_split=False)` run the same construction as any other year — the same `h2i` node union, the same normalisation, the same directed edges. Each gets a flat `test_mask`, no `fold_id`. Each of the two graphs is built exactly once and never rebuilt or modified between folds or between models — every fold of every architecture scores the identical fixed graph.

### 8.2 How one fold scores one test year

Inside `train_gnn_sequential()`, scoring happens immediately after threshold tuning (§6), while the model is still loaded on the device from that fold's training run (full code in §5.2). Both test years are scored back-to-back by the same fold's model, at that same fold's frozen `gnn_thresh`. No retraining happens between them — 2022→2023 is scored, then 2023→2024 is scored, using literally the same trained weights and the same threshold both times. LR and RF follow the identical pattern with `.predict_proba()` in place of a forward pass.

**Each fold uses its own threshold — not one threshold shared across all five folds.** Fold 3's model started from a different random initialisation and trained on a different 4/5 slice of each training year than fold 1's model, so fold 3's `gnn_thresh` (tuned on fold 3's own predictions over the evaluation year, §6) will generally differ slightly from fold 1's. When the five folds are later averaged (§8.3), what's being combined is five self-consistent *(model, threshold)* pairs — not five sets of predictions forced through one shared cutoff.

### 8.3 How the 5 folds become one number, for one test year

`run_gnn_kfold()` (§4) calls `train_gnn_sequential()` five times and collects each fold's `results[pair]` into a list, per test year. So `fold_results[(2022,2023)]` ends up holding **5 separate `evaluate()` outputs** — one per fold — each computed independently, at that fold's own threshold, on the exact same 2022→2023 graph and `test_mask`. `summarize_folds()` reduces those five into one summary:

```python
def summarize_folds(fold_results, model_name):
    summary = {}
    for pair, folds in fold_results.items():
        keys  = ['auc','ap','sens','spec','f1','f2','thresh']
        means = {k: float(np.mean([f[k] for f in folds])) for k in keys}
        stds  = {k: float(np.std([f[k] for f in folds]))  for k in keys}
        # Test years: same fixed test set across all folds → safe to soft-vote (mean probs)
        # Train years: each fold's train mask is a different subset → must concatenate
        prob_lens = [len(f['probs']) for f in folds]
        if len(set(prob_lens)) == 1:
            probs = np.mean([f['probs'] for f in folds], axis=0)
            gt    = folds[0]['gt']
        else:
            probs = np.concatenate([f['probs'] for f in folds])
            gt    = np.concatenate([f['gt']    for f in folds])
        cm = np.mean([f['cm'] for f in folds], axis=0).round().astype(int)
        summary[pair] = {**means, 'std': stds, 'cm': cm, 'probs': probs, 'gt': gt,
                          'name': f"{model_name} {pair[0]}->{pair[1]}"}
    return summary
```

**This is the "mean over 5 folds" figure that appears in every results table (§16).** It's a plain arithmetic mean of five independently-computed scalar metrics — not a metric recomputed from pooled or averaged predictions. The **fold-averaged confusion matrix** (`cm`) that feeds the confusion-matrix plots is likewise a simple element-wise mean of the five folds' individual confusion matrices, rounded to the nearest integer — so a plotted cell value like "62.4" true positives is exactly that: an average across 5 folds, not a real observed count.

Separately, because every fold scores the exact same fixed test-year node set (unlike the training years, where each fold's `train_mask` selects a genuinely different subset), `summarize_folds()` *also* builds a soft-voted probability array — the five folds' predicted probabilities, averaged row for row. This averaged-probability array feeds the ROC curve plots — one representative curve for "GCN on 2022→2023," rather than five overlapping ones, with the legend label built as `f"{model_name} (AUC={r['auc']:.3f}±{r['std']['auc']:.3f})"`. **It is not used to recompute the table's AUC / PR-AUC / sensitivity / etc.** — those come from the `means`/`stds` dict above, built from each fold's own already-thresholded metrics. The soft-voted array and the mean-of-metrics are two separate outputs of the same function, serving two different purposes: one feeds a plot, the other feeds a table.

### 8.4 How the two test years become one headline number

Everything above happens **independently** for 2022→2023 and for 2023→2024 — at no point are the two years' labelled nodes combined into one evaluation set. The "2022–2024" figure quoted throughout this project (and in the practicum paper's Table IV, captioned "TEST-YEAR PERFORMANCE (2022–2024 POOLED)") comes from a **second, separate averaging step**, applied after both years already have their own fold-averaged numbers:

```python
rows = []
for model_name, res_dict in all_model_results.items():
    for pair, r in res_dict.items():
        rows.append({'Model': model_name, 'Year': f"{pair[0]}->{pair[1]}",
                     'AUC': r['auc'], 'AUC_std': r['std']['auc'], ...})

df  = pd.DataFrame(rows)
avg = df.groupby('Model')[['AUC','AUC_std','PR-AUC','PR-AUC_std', ...]].mean()
avg = avg.reindex(['LR','RF','GraphSAGE','GCN','GAT'])
```

So the "pooled" number is a **mean of two means**: each test year is first independently averaged across its 5 folds (§8.3), producing one row per (model, year); those two year-level rows are then averaged again, unweighted, into one final row per model. **"2022–2024 pooled" does not mean the two years' herds were concatenated into one larger test set and scored together** — it means two already-summarised numbers were averaged a second time. The same logic applies to the reported `_std` columns: the "AUC std" shown in a headline table is the mean of 2022→2023's fold-std and 2023→2024's fold-std, not a standard deviation recomputed from all 10 (5 folds × 2 years) individual evaluations pooled together.

The SMOTE ablation's model-selection step (§17.1) uses this identical two-level mean:

```python
best_name = max(all_model_results, key=lambda m: np.mean([all_model_results[m][p]['auc'] for p in TEST_PAIRS]))
```

— "best model by mean test AUC" is exactly this mean-of-two-year-means pattern, applied to pick which architecture the SMOTE ablation runs on.

This two-level structure is worth having straight for the viva: *fold-level* averaging (§8.3) answers "how consistent is this model across different training splits," while the *year-level* averaging on top (§8.4) answers "how consistent is this model across different future years." Collapsing both into one headline number is convenient for a slide, but the two sources of variance are conceptually different — and only the fold-level one is visible at all in the reported `_std` columns.

---

## 9. Data Sources & Database Schema

The database, `btb.duckdb`, is built once by `10_build_duckdb.py` — a standalone script, run before any notebook, in five steps:

```
Step 1  Create schema (5 tables + 4 views/macros)
Step 2  For each year 2016-2024:
          • Load herd_number    → fact_herd_composition
          • Load herd_status    → fact_herd_status
          • Load animal_test    → fact_herd_test_summary  (aggregated via SQL GROUP BY — never loads 8M rows)
          • Load animal_move    → fact_herd_movement      (aggregated via SQL GROUP BY — never loads 3M rows)
Step 3  Populate dim_herd (master herd list)
Step 4  Create views (vw_node_features, vw_labels, vw_edges, plus a combined macro)
Step 5  Verify row counts
```

The script's own header notes two data-availability facts baked in from the start: `animal_test_2020` is **missing entirely** (Step [C] skips 2020 automatically when `find_file()` returns `None` — this is a file that doesn't exist, not merely "unreliable due to COVID," though the two facts are related), and `animal_move_2019` has 0 usable herd-to-herd edges because every herd ID in that file is anonymised.

### 9.1 Tables

| Table | Source file(s) | Granularity |
|---|---|---|
| `dim_herd` | Derived | One row per unique herd across all years |
| `fact_herd_composition` | `herd_number_YYYY.csv` | One row per (herd, year, quarter) |
| `fact_herd_status` | `herd_status_YYYY.csv` | One row per (herd, year, status event) |
| `fact_herd_test_summary` | `animal_test_YYYY.csv` | One row per (herd, year), aggregated from **8.7M+** animal-level rows |
| `fact_herd_movement` | `animal_move_YYYY.csv` | One row per (from-herd, to-herd, year), aggregated from **3M+** movement records |

```
dim_herd
  herd_id (PK), first_seen_year, last_seen_year

fact_herd_composition
  herd_id, year, quarter (PK)
  cattle_number, beef/dairy male/heifer/cow numbers,
  sheep_total, goat_total, herd_has_deer, herd_has_equine,
  beef/dairy male/heifer/cow imported/exported counts

fact_herd_status
  herd_id, year
  status_group, status, status_group_level,
  date_from, date_to, breakdown_disease, breakdown_test_type

fact_herd_test_summary
  herd_id, year (PK)
  total_tested, total_positive, total_inconclusive,
  pct_positive, herd_size_at_test

fact_herd_movement
  from_herd_id, to_herd_id, year (PK)
  animal_count, edge_weight
```

### 9.2 `vw_node_features` — the exact SQL

```sql
CREATE OR REPLACE MACRO vw_node_features(feat_year) AS TABLE
SELECT
    c.herd_id,
    AVG(c.cattle_number)         AS cattle_number,
    AVG(c.beef_male_number)      AS beef_male_number,
    AVG(c.beef_heifer_number)    AS beef_heifer_number,
    AVG(c.beef_cow_number)       AS beef_cow_number,
    AVG(c.dairy_male_number)     AS dairy_male_number,
    AVG(c.dairy_heifer_number)   AS dairy_heifer_number,
    AVG(c.dairy_cow_number)      AS dairy_cow_number,
    AVG(c.sheep_total)           AS sheep_total,
    AVG(c.goat_total)            AS goat_total,
    MAX(c.herd_has_deer::INT)    AS herd_has_deer,
    MAX(c.herd_has_equine::INT)  AS herd_has_equine,
    SUM(c.beef_male_imported + c.beef_heifer_imported + c.beef_cow_imported +
        c.dairy_male_imported + c.dairy_heifer_imported + c.dairy_cow_imported)  AS total_imported,
    SUM(c.beef_male_exported + c.beef_heifer_exported + c.beef_cow_exported +
        c.dairy_male_exported + c.dairy_heifer_exported + c.dairy_cow_exported)  AS total_exported,
    CASE WHEN AVG(c.cattle_number) > 0
         THEN AVG(c.beef_male_number + c.beef_heifer_number + c.beef_cow_number) / AVG(c.cattle_number)
         ELSE 0 END AS feat_pct_beef,
    CASE WHEN AVG(c.cattle_number) > 0
         THEN AVG(c.dairy_male_number + c.dairy_heifer_number + c.dairy_cow_number) / AVG(c.cattle_number)
         ELSE 0 END AS feat_pct_dairy,
    MAX(CASE WHEN s.status_group = 'TB_BREAKDOWN' THEN 1 ELSE 0 END) AS feat_prev_breakdown,
    MAX(CASE WHEN s.status_group = 'TB_RISK'      THEN 1 ELSE 0 END) AS feat_prev_risk,
    COALESCE(t.total_tested,        0)    AS total_tested,
    COALESCE(t.total_positive,      0)    AS total_positive,
    COALESCE(t.total_inconclusive,  0)    AS total_inconclusive,
    COALESCE(t.pct_positive,        0.0)  AS feat_pct_positive,
    COALESCE(t.herd_size_at_test,   0.0)  AS herd_size_at_test
FROM fact_herd_composition c
LEFT JOIN fact_herd_status       s ON c.herd_id = s.herd_id AND s.year = feat_year
LEFT JOIN fact_herd_test_summary t ON c.herd_id = t.herd_id AND t.year = feat_year
WHERE c.year = feat_year
GROUP BY c.herd_id, t.total_tested, t.total_positive, t.total_inconclusive, t.pct_positive, t.herd_size_at_test
```

Three things worth calling out precisely:

- **Composition figures are quarter-averaged, not summed or point-in-time.** `fact_herd_composition` has one row per (herd, year, *quarter*); `vw_node_features` takes `AVG(...)` across whichever quarters exist for that herd-year, giving a smoothed annual figure rather than a single snapshot date.
- **`herd_has_deer` and `herd_has_equine` use `MAX(...::INT)`**, not `AVG` — a boolean flag, `1` if the herd had deer/equines in *any* quarter of that year, `0` otherwise.
- **`feat_prev_breakdown` / `feat_prev_risk` are same-year features, explicitly not labels.** They're derived from `fact_herd_status` for `feat_year` itself (via the `s.year = feat_year` join condition) — i.e. whether the herd already had a TB breakdown/risk flag *during the feature year itself*, which is legitimately known at prediction time (it's part of that year's completed record) and is different from `vw_labels`' breakdown flag for the *following* year.

This view returns **22 raw candidate columns** (excluding `herd_id`) before the multicollinearity drop in §10.

### 9.3 `vw_labels` and `vw_edges`

```sql
CREATE OR REPLACE MACRO vw_labels(lbl_year) AS TABLE
SELECT herd_id, MAX(CASE WHEN status_group = 'TB_BREAKDOWN' THEN 1 ELSE 0 END) AS label
FROM fact_herd_status
WHERE year = lbl_year
GROUP BY herd_id
```

```sql
CREATE OR REPLACE MACRO vw_edges(feat_year) AS TABLE
SELECT from_herd_id AS source, to_herd_id AS destination, animal_count, edge_weight
FROM fact_herd_movement
WHERE year = feat_year AND from_herd_id IS NOT NULL AND to_herd_id IS NOT NULL
```

`vw_edges` does no further computation — it's a thin pass-through with a rename. Both `animal_count` and `edge_weight` are exposed by the view, but `load_raw()` (§9.5) only ever selects `edge_weight` into the pipeline; `animal_count` stays in the database for inspection/debugging, never reaching the model as an input.

### 9.4 How `edge_weight` is calculated, in detail

This happens once, at **database-build time**, in `10_build_duckdb.py` — not inside `build_graph()` and not at training time. By the time PyTorch ever sees a graph, every edge weight is already a fixed number sitting in `fact_herd_movement`.

**Step 1 — aggregate raw movement rows into (from, to, year) counts.** The raw `animal_move_YYYY.csv` files are one row per animal per movement event. These get grouped in SQL, with several filters applied *before* counting:

```sql
INSERT OR IGNORE INTO fact_herd_movement
SELECT
    MOVED_FROM_BUSINESS_REF_ID AS from_herd_id,
    MOVED_TO_BUSINESS_REF_ID   AS to_herd_id,
    MOVE_YEAR                  AS year,
    COUNT(*)                   AS animal_count,
    0.0                        AS edge_weight   -- filled in step 2
FROM read_csv_auto('{path}', sample_size=-1)
WHERE MOVED_FROM_BUSINESS_REF_ID IS NOT NULL
  AND MOVED_TO_BUSINESS_REF_ID   IS NOT NULL
  AND MOVE_IS_IMPORT = 'N'
  AND MOVE_IS_EXPORT = 'N'
  AND MOVED_FROM_BUSINESS_REF_ID != MOVED_TO_BUSINESS_REF_ID
  AND MOVE_YEAR = {year}
GROUP BY MOVED_FROM_BUSINESS_REF_ID, MOVED_TO_BUSINESS_REF_ID, MOVE_YEAR
```

Four filters matter here, and each has a direct consequence for what the graph can and can't represent:

- **Both herd IDs must be non-null.** Movements with missing origin or destination can't become a graph edge at all — they're dropped before aggregation, not zero-weighted.
- **`MOVE_IS_IMPORT = 'N'` and `MOVE_IS_EXPORT = 'N'`.** Cross-border movements (into or out of the country) are excluded entirely. The graph only ever represents domestic herd-to-herd trade.
- **`from_herd_id != to_herd_id`.** Self-loops from the raw data are explicitly excluded at this stage (`build_graph()` never adds its own self-loops in the data layer either — GCN and GAT's self-loop, `Ã=A+I`, is a purely internal, architecture-level mechanism inside `GCNConv`/`GATConv`, not something present in `edge_index` itself).
- **`animal_count` is a row count, not a deduplicated animal count.** `COUNT(*)` counts movement *records*, and there's no `ANIMAL_ID`-based deduplication anywhere in this query. If the same animal moved from herd A to herd B twice in a year, that's `animal_count = 2` for that edge. This is why the project's own terminology is careful to say "movement weight" or "relative movement count," never "unique animals traded."

**Step 2 — normalise within that year only.**

```sql
UPDATE fact_herd_movement
SET edge_weight = animal_count::FLOAT / (
    SELECT MAX(animal_count) FROM fact_herd_movement WHERE year = {year}
)
WHERE year = {year}
```

Min-max normalisation to `[0, 1]`, scoped to a single year — the denominator is that year's single largest `animal_count` across *all* herd pairs, not a global maximum across 2016–2024. `edge_weight = 1.0` means "this was the busiest herd-to-herd pair in this particular year," nothing more. This runs independently, year by year, inside a loop over 2016–2024 — the max for 2017 has no bearing on the max for 2018.

**Step 3 — this value is frozen from that point on.** Nothing downstream ever recomputes `edge_weight`. `build_graph()` just reads it out of `vw_edges` and drops it into `edge_attr` unchanged; it is never updated during training, never touched by node-feature normalisation (`GLOBAL_MEAN`/`GLOBAL_STD` apply only to `x`, never to `edge_attr`), and is identical across every fold and every model that uses that year's graph.

### 9.5 The 2019 exception — in full, with exact numbers

`animal_move_2019.csv` has every herd ID anonymised at source, so the standard aggregation above produces **zero** real edges for that year. 2019's edges are instead synthesised as the intersection of 2018's and 2020's edges, generated separately in `EDA_bTB_Dataset.ipynb` and then loaded into the database:

```python
# EDA_bTB_Dataset.ipynb — building the proxy edge set
common_keys = set(edges_2018.keys()) & set(edges_2020.keys())
proxy_edges = pd.DataFrame([
    {
        'source': k[0], 'destination': k[1],
        'animal_count': int((edges_2018[k] + edges_2020[k]) / 2),   # average of the two surrounding years
        'synthetic': True, 'year': 2019,
    }
    for k in common_keys
])
proxy_edges['edge_weight'] = proxy_edges['animal_count'] / proxy_edges['animal_count'].max()
proxy_edges.to_csv("processed/synthetic_edges_2019.csv", index=False)
```

**Actual output from this cell:**

```
Intersection (2018 ∩ 2020) = 218,148 edges
  → 43.1% of 2018 edges are stable
  → 30.0% of 2020 edges are stable
Average animals per edge: 19.5
```

So the 2019 synthetic graph has exactly **218,148 edges** — meaning 43.1% of 2018's herd-pairs persisted through to 2020 (and thus qualify as "stable" trading relationships assumed to have continued through 2019), while only 30.0% of 2020's pairs pre-existed in 2018 (2020 simply has more total edges than 2018, so a smaller fraction of the larger set overlaps). Each synthetic edge's `animal_count` is literally **the average of that specific herd-pair's 2018 and 2020 counts**, rounded down to an integer — not "whatever count happened to survive," but a deliberately computed mean.

`10_build_duckdb.py` then loads this CSV in with its own separate normalisation pass:

```python
synth = pd.read_csv("processed/synthetic_edges_2019.csv")
max_count = synth['animal_count'].max()
synth['edge_weight'] = synth['animal_count'] / max_count
synth = synth.rename(columns={'source': 'from_herd_id', 'destination': 'to_herd_id'})
synth['year'] = 2019
con.execute("INSERT OR IGNORE INTO fact_herd_movement SELECT * FROM synth")
```

Two things worth flagging precisely for the viva:

- **The synthetic edges get their own normalisation**, using `max(animal_count)` computed over the synthetic set itself — not reusing 2018's or 2020's max, and not the same three-line `UPDATE ... WHERE year={year}` SQL pattern used for every other year (this one runs in pandas, on the already-loaded intersection, before insertion). The underlying min-max-to-`[0,1]` logic is identical; only the implementation differs because the input is a derived intersection, not a fresh CSV.
- **2019's `edge_weight` is a step further removed from ground truth than any other year's.** It reflects a herd pair's *average* trading intensity across the two surrounding years, not anything actually observed in 2019 itself. The reasoning behind the whole approach — a relationship present in both the year before and the year after almost certainly existed in between too — is a standard temporal-interpolation assumption for a single missing year, not an attempt to reconstruct the true 2019 movements.

### 9.6 `load_raw()` — how the notebook actually pulls data out of DuckDB

```python
def load_raw(feat_yr, label_yr):
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        nf = con.execute(f'SELECT * FROM vw_node_features({feat_yr})').df()
        ef = con.execute(f'SELECT source,destination,edge_weight FROM vw_edges({feat_yr})').df()
        lf = con.execute(f'SELECT herd_id,label FROM vw_labels({label_yr})').df()
    except Exception as e:
        con.close(); print(f"  SKIP {feat_yr}->{label_yr}: {e}"); return None
    con.close()
    if nf.empty or lf.empty: return None
    fc = [c for c in nf.columns if c != 'herd_id']
    return {'nf': nf, 'ef': ef, 'lf': lf, 'fc': fc}
```

`feat_yr` and `label_yr` are passed as *separate* arguments to `vw_node_features`/`vw_edges` versus `vw_labels` — this is the mechanism that actually implements the "features from year N, label from year N+1" pairing (§9.7); the two views are queried against different year arguments in the same function call. Each year pair opens its own read-only DuckDB connection, pulls three pandas DataFrames, and closes the connection immediately — `raw_cache` (a plain dict keyed by `(feat_yr, label_yr)`) then holds all six year-pairs' raw data in memory for the rest of the notebook, so the database itself is only touched once per pair, at the very start.

### 9.7 Feature/label year-pairing and dataset constants

```python
TRAIN_PAIRS = [(2016,2017), (2017,2018), (2018,2019)]
VAL_PAIR    = (2021,2022)
TEST_PAIRS  = [(2022,2023), (2023,2024)]
K_FOLDS     = 5
```

Features, movement, and composition come from calendar year *N*; the label comes from year *N+1*.

### 9.8 Scale per year-pair

| Year pair | Role | Herds (row count) | Edges | bTB+ herds |
|---|---|---|---|---|
| 2016→2017 | Train | 110,477 | 132,492 | 5,730 |
| 2017→2018 | Train | 111,311 | 482,764 | 5,842 |
| 2018→2019 | Train | 110,530 | 504,366 | 6,023 |
| 2021→2022 | Validation | 109,166 | 640,850 | 6,968 |
| 2022→2023 | Test | 108,403 | 496,288 | 7,555 |
| 2023→2024 | Test | 107,129 | 481,599 | 7,968 |

These are the row counts returned by the DuckDB views. The actual PyG graphs are larger, since the node universe also includes edge-only herds (§2.1) — e.g. 185,199 total nodes for 2016→2017 versus 110,477 feature rows. bTB+ prevalence rises steadily across the period (~5.2% in the earliest training year to ~7.4% in the final test year), which matters for interpreting the results (§16.3).

---

## 10. Feature Preparation

### 10.1 The full 22-column candidate list, and exactly which 18 survive

`vw_node_features` (§9.2) returns 22 raw candidate columns (excluding `herd_id`). Four are dropped for multicollinearity, using the threshold **|Pearson r| > 0.8 or VIF > 10**, computed once on the pooled training-year features:

```python
DROP_FEATURES = {
    'feat_pct_dairy',       # r=-0.953 with feat_pct_beef (keep beef)
    'dairy_heifer_number',  # r=+0.873 with dairy_cow_number (keep cow)
    'cattle_number',        # VIF=53.57
    'herd_has_deer',        # VIF=inf
}
fc_names = [f for f in raw_cache[TRAIN_PAIRS[0]]['fc'] if f not in DROP_FEATURES]
```

The **exact 18 kept features**, grouped into the five themes referenced throughout this project:

| Theme | Features (18 total) |
|---|---|
| Herd composition (8) | `beef_male_number`, `beef_heifer_number`, `beef_cow_number`, `dairy_male_number`, `dairy_cow_number`, `sheep_total`, `goat_total`, `herd_has_equine` |
| Movement activity (2) | `total_imported`, `total_exported` |
| Enterprise type (1) | `feat_pct_beef` |
| Recent TB history (2) | `feat_prev_breakdown`, `feat_prev_risk` |
| Testing history (5) | `total_tested`, `total_positive`, `total_inconclusive`, `feat_pct_positive`, `herd_size_at_test` |

The 4 dropped — `cattle_number`, `dairy_heifer_number`, `feat_pct_dairy`, `herd_has_deer` — are exactly the ones with a kept "sibling" feature already covering the same information (`feat_pct_beef` instead of `feat_pct_dairy`; `dairy_cow_number` instead of `dairy_heifer_number`) or no independent signal at all (`cattle_number` redundant with the per-category counts above it; `herd_has_deer` perfectly collinear with something else in the set).

### 10.2 How the correlation and VIF checks actually work

```python
feat_df = pd.DataFrame(all_train_feats, columns=fc_names)   # NB: already-dropped-features feature matrix

corr = feat_df.corr()
CORR_THRESH = 0.8
pairs = []
for i in range(len(fc_names)):
    for j in range(i+1, len(fc_names)):
        r = corr.iloc[i, j]
        if abs(r) > CORR_THRESH:
            pairs.append((fc_names[i], fc_names[j], r))
```

A Pearson correlation heatmap (`seaborn.heatmap`, saved to `feature_correlation.png`) is generated across all candidate features, then every pair exceeding `|r| > 0.8` is printed explicitly.

```python
# VIF_i = 1 / (1 - R^2) from regressing feature i on all other features.
vif_rows = []
X_all = feat_df.values
for i, name in enumerate(fc_names):
    y_i = X_all[:, i]
    X_others = np.delete(X_all, i, axis=1)
    r2 = LinearRegression().fit(X_others, y_i).score(X_others, y_i)
    vif = np.inf if r2 >= 1.0 else 1.0 / (1.0 - r2)
    vif_rows.append({'Feature': name, 'VIF': vif})
```

**VIF is computed with plain `sklearn.LinearRegression`, not `statsmodels`** — a deliberate implementation choice to avoid pulling in a second regression library just for this one diagnostic, since `LinearRegression` was already a dependency for other parts of the codebase. The formula is the standard one: for each candidate feature *i*, regress it on every *other* candidate feature, take the R² of that regression, and compute VIF₁ = 1/(1−R²). A VIF of infinity (as with `herd_has_deer`) means that feature is regressed with R²=1.0 against the others — perfect linear reconstruction, i.e. genuinely redundant information, not just strongly correlated.

**Important sequencing note:** this correlation/VIF analysis happens *once*, on the un-dropped candidate set, and its output (the printed pairs and the VIF table) is what a human read to decide on the four entries in `DROP_FEATURES` — `DROP_FEATURES` itself is a hardcoded set written into the notebook's first cell, not something recomputed programmatically from the correlation/VIF cell's output on each run. The correlation/VIF cell exists to *justify and display* the choice, not to *make* it live.

### 10.3 Global normalisation statistics

```python
all_train_feats = np.vstack([
    raw_cache[p]['nf'][fc_names].values
    for p in TRAIN_PAIRS if p in raw_cache
]).astype(np.float32)

GLOBAL_MEAN = all_train_feats.mean(axis=0)
GLOBAL_STD  = all_train_feats.std(axis=0)
GLOBAL_STD[GLOBAL_STD == 0] = 1
```

`GLOBAL_MEAN`/`GLOBAL_STD` are computed once, per-column, from the three training years' feature rows stacked together (`np.vstack`) — pooled across all three years simultaneously, not computed separately per year and then averaged. The `GLOBAL_STD[GLOBAL_STD == 0] = 1` guard prevents a division-by-zero for any feature that happened to be constant across every training-year herd (none of the 18 kept features actually hit this in practice, but the guard is there defensively). These two vectors, each of length 18, are then reused unchanged inside every call to `build_graph()`, for every year — training, validation, and test alike (§2.1) — which is what guarantees no information from a later year ever leaks into how an earlier year's features are scaled.

---

## 11. Model Architectures

Notation: $v, u$ are nodes (herds); $l$ is the layer index; $h_v^{(l)}$ is herd $v$'s embedding at layer $l$, with $h_v^{(0)} = x_v$ (the 18-dim feature vector); $N(v)$ is $v$'s trading partners; $w_{u,v}$ is the normalised movement volume on edge $(u,v)$.

### 11.1 Shared wrapper

All three GNNs share two graph-convolution layers, each followed by the identical fixed wrapper:

$$h_v^{(l)} = \text{Dropout}_{0.3}\big(\text{ReLU}(\text{BatchNorm}(\cdot))\big)$$

followed by `nn.Linear(hidden_dim, 2)`. The `Data` object itself holds zero learnable parameters — all weights live in the model object, accessible via `model.state_dict()`.

### 11.2 GraphSAGE

```python
class GraphSAGEModel(nn.Module):
    def __init__(self, in_ch, hid=128, out=2, drop=0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hid)
        self.conv2 = SAGEConv(hid, hid//2)
        self.bn1   = nn.BatchNorm1d(hid)
        self.bn2   = nn.BatchNorm1d(hid//2)
        self.fc    = nn.Linear(hid//2, out)
        self.drop  = drop
    def forward(self, x, ei, edge_attr=None):
        # ponytail: PyG's SAGEConv has no edge-weight support; edge_attr kept
        # only so this model shares a call signature with GCN/GAT.
        x = F.dropout(F.relu(self.bn1(self.conv1(x,ei))), p=self.drop, training=self.training)
        x = F.dropout(F.relu(self.bn2(self.conv2(x,ei))), p=self.drop, training=self.training)
        return self.fc(x)
```

$$h_v^{(l)} = W_1^{(l)} h_v^{(l-1)} + W_2^{(l)} \cdot \underset{u \in N(v)}{\text{mean}}\, h_u^{(l-1)}$$

$W_1^{(l)}$ and $W_2^{(l)}$ are learned independently — the model can weigh "what herd $v$ looks like" against "what $v$'s partners look like on average" differently at each layer. **`edge_attr` is a parameter of `forward()` purely for call-signature compatibility with GCN and GAT — it's never actually passed into `SAGEConv`, which has no edge-weight input at all.** The notebook's own comment calls this the "ponytail": dead weight kept only so `train_gnn_sequential()` can call all three model classes identically. Dimensions: 18 → 128 → 64.

### 11.3 GCN

```python
class GCNModel(nn.Module):
    def __init__(self, in_ch, hid=128, out=2, drop=0.3):
        super().__init__()
        self.conv1 = GCNConv(in_ch, hid)
        self.conv2 = GCNConv(hid, hid//2)
        self.bn1   = nn.BatchNorm1d(hid)
        self.bn2   = nn.BatchNorm1d(hid//2)
        self.fc    = nn.Linear(hid//2, out)
        self.drop  = drop
    def forward(self, x, ei, edge_attr=None):
        ew = edge_attr.squeeze(-1) if edge_attr is not None else None
        x = F.dropout(F.relu(self.bn1(self.conv1(x,ei,ew))), p=self.drop, training=self.training)
        x = F.dropout(F.relu(self.bn2(self.conv2(x,ei,ew))), p=self.drop, training=self.training)
        return self.fc(x)
```

$$h_v^{(l)} = \Theta^{(l)\top} \sum_{u \in N(v)\cup\{v\}} \frac{w_{u,v}}{\sqrt{\hat{d}_u \hat{d}_v}} \, h_u^{(l-1)}$$

Aggregates over $v$'s neighbourhood including itself (self-loop $\tilde{A}=A+I$, added internally by `GCNConv` — this is *not* the same thing as the SMOTE ablation's explicit bidirectional edges in §17.2, which live in `edge_index` itself), with $\hat{d}_v = 1 + \sum_{u \in N(v)} w_{u,v}$. Movement volume enters as a **fixed linear multiplier**; only $\Theta^{(l)}$ is learned. `edge_attr.squeeze(-1)` converts the `[E, 1]` column-vector shape down to the flat `[E]` shape `GCNConv` expects. Dimensions match GraphSAGE (128, 64).

### 11.4 GAT

```python
class GATModel(nn.Module):
    def __init__(self, in_ch, hid=64, out=2, heads=4, drop=0.3):
        super().__init__()
        self.conv1 = GATConv(in_ch, hid, heads=heads, dropout=drop, concat=True, edge_dim=1)
        self.conv2 = GATConv(hid*heads, hid, heads=1, dropout=drop, concat=False, edge_dim=1)
        self.bn1   = nn.BatchNorm1d(hid*heads)
        self.bn2   = nn.BatchNorm1d(hid)
        self.fc    = nn.Linear(hid, out)
        self.drop  = drop
    def forward(self, x, ei, edge_attr=None):
        x = F.dropout(F.relu(self.bn1(self.conv1(x,ei,edge_attr))), p=self.drop, training=self.training)
        x = F.dropout(F.relu(self.bn2(self.conv2(x,ei,edge_attr))), p=self.drop, training=self.training)
        return self.fc(x)
```

$$e_{v,u} = \text{LReLU}\big(a_s^\top\Theta_s h_v + a_t^\top\Theta_t h_u + a_e^\top\Theta_e w_{u,v}\big)$$
$$\alpha_{v,u} = \frac{\exp(e_{v,u})}{\sum_{k \in N(v)\cup\{v\}} \exp(e_{v,k})} \qquad h_v^{(l)} = \sum_{u \in N(v)\cup\{v\}} \alpha_{v,u}\,\Theta_t h_u^{(l-1)}$$

`edge_dim=1` is required at construction, or `GATConv` silently ignores `edge_attr` entirely (no error, no warning — it just stops using movement volume). Unlike GCN, GAT passes `edge_attr` straight through without a `.squeeze(-1)` call — `GATConv`'s internal attention mechanism expects the `[E, 1]` shape directly. $w_{u,v}$ enters as one *learned* term inside the attention score rather than a fixed multiplier. First layer: 4 heads (`GRID`'s tuned version later tests up to 8 — §14), concatenated (18 → 256, i.e. 64 per head × 4 heads). Second layer: 1 head, no concatenation (256 → 64).

### 11.5 Baselines

```python
lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, C=1.0)
```

```python
rf_model = RandomForestClassifier(100, class_weight='balanced', max_depth=10, random_state=42, n_jobs=-1)
```

- **LR:** features standardised per fold (`StandardScaler` fit on that fold's training data only, then applied to that fold's validation/test data — never fit on anything but the current fold's training set).
- **RF:** no standardisation — tree-based models are scale-invariant, so `StandardScaler` is skipped entirely for RF, unlike LR.

**A genuine discrepancy worth knowing about:** the RF training block's progress `print()` statement reads

```python
print(f"\n  Fold {fold+1}/{K_FOLDS}: 300 trees, max_depth=15, thresh={rf_thresh:.2f}")
```

— but the actual `RandomForestClassifier(...)` call two lines above it uses **100 trees and `max_depth=10`**, not 300/15. This is a stale print string that doesn't match the real hyperparameters (likely left over from an earlier version of the notebook where those values were briefly 300/15 before being changed back to 100/10, without the print statement being updated). Every number in this project's actual results tables reflects the true 100-tree, `max_depth=10` model — the printed console log during training is simply wrong on this one line. Worth having ready in case anyone asks "why does the printed output say 300 trees" — because it's a cosmetic bug in a `print()` string, not a description of what actually trained.

Both baselines see only a herd's own 18 features, via `build_tabular_fold()` — never trading partners:

```python
def build_tabular_fold(fold):
    """Combined training-year tabular features/labels for one k-fold split (LR and RF)."""
    X_list, y_list = [], []
    for pair in TRAIN_PAIRS:
        g = graphs.get(pair)
        if g is None: continue
        tm, _ = fold_masks(g, fold)
        X_list.append(g.x.numpy()[tm.numpy()])
        y_list.append(g.y.numpy()[tm.numpy()])
    return np.vstack(X_list), np.concatenate(y_list)
```

This is what isolates the graph structure's contribution: LR and RF use the *same* `fold_masks()` / `TRAIN_PAIRS` / `VAL_PAIR` / `TEST_PAIRS` machinery as the GNNs, just reading `g.x[mask]` as a plain feature matrix instead of feeding the whole graph through a model. Note `build_tabular_fold()` pools **all three training years together** into one `X_TRAIN`/`y_TRAIN` for a single LR/RF fit — unlike the GNNs, which never see the three years pooled at once, only sequentially (§4). LR and RF are trained once per fold (5 total fits each), not once per fold per year.

### 11.6 Feature importance and SHAP — what else each block computes

Beyond the metrics in `evaluate()`, each baseline block also computes an explainability signal, per fold:

- **LR:** `shap.LinearExplainer(lr_model, X_train_lr).shap_values(X_val_lr)` — SHAP values computed on the fixed validation set (`X_VAL`), using the closed-form linear explainer (fast, exact for a linear model).
- **RF:** `rf_model.feature_importances_` (Gini importance, from the trees' internal split structure) **and** `shap.TreeExplainer(rf_model).shap_values(...)` — computed on a random 500-row subsample of the validation set (`_shap_n = min(500, len(X_VAL))`), because `TreeExplainer` is $O(n \times n_{trees} \times depth)$ and too slow to run on the full ~100K-row validation set. The notebook's own comment is explicit about why both are reported: "Gini reflects the trees' internal split structure, SHAP reflects each feature's actual contribution to predictions on the held-out validation set" — they can and do disagree.
- **`pos_class_shap()`** normalises SHAP's output shape across library versions (some return a list of per-class arrays, some return a 3D array) down to just the positive-class (TB+) values, since that's the class of interest.

The three GNNs have no equivalent SHAP step in the main notebook — no explainability values are computed for GraphSAGE, GCN, or GAT.

---

## 12. Cost Function

```python
n_pos = int((g.y[train_mask] == 1).sum())
n_neg = int((g.y[train_mask] == 0).sum())
pw    = n_neg / max(n_pos, 1)
crit  = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pw]))
```

$w_{pos} = n_{neg}/n_{pos}$, computed fresh from `train_mask` at the start of **every training year** — not once globally. The negative class keeps weight 1.0. Misclassifying a bTB-positive herd becomes roughly 17–18× costlier than misclassifying a clear one, tracking that specific year's actual imbalance (which drifts slightly: ~5.2%, 5.2%, 5.4% positive across the three training years — printed live during training as `f"(TB+ train: {n_pos:,}, ratio 1:{n_neg//max(n_pos,1)})"`). LR and RF achieve the same underlying goal via scikit-learn's `class_weight='balanced'`, applied through the library's built-in inverse-frequency mechanism rather than an explicitly-computed `w_pos`.

This weighting is the reason SMOTE was tested as an *alternative* strategy (§17) — the two are competing answers to the same imbalance problem.

---

## 13. Hyperparameters

These are the **fixed defaults** used for the main comparison run (the notebook this whole document is otherwise grounded in). §14 covers the separate grid-search experiment that tunes these per-model.

| Parameter | Value |
|---|---|
| Hidden dim, layer 1 (GraphSAGE, GCN) | 128 |
| Hidden dim, layer 1 (GAT) | 64 × 4 heads = 256 |
| Hidden dim, layer 2 (all) | 64 |
| Output classes | 2 |
| Dropout | 0.3 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Weight decay | 1 × 10⁻⁴ |
| Max epochs per training year | 100 |
| Early stopping patience | 25 epochs |
| LR scheduler | ReduceLROnPlateau |
| Scheduler factor / patience | 0.5 / 10 epochs |

Training is **full-batch**: the entire graph passes through the model in one forward pass per epoch (§4), not mini-batches, since the graphs fit comfortably in memory and full-batch training avoids mini-batch sampling noise.

---

## 14. Hyperparameter Tuning — Grid Search (v3 Experiment)

A separate notebook, `bTB_GNN_Architecture_Comparison_v3.ipynb`, reruns the entire comparison with grid-searched hyperparameters instead of the fixed defaults in §13. Structurally it's the same six-block pipeline (§1) with one new block inserted between the multicollinearity check and the model-training blocks.

### 14.1 The search space

```python
TUNE_FOLD   = 0    # fold used for grid search; all 5 folds used for final evaluation
BEST_PARAMS = {}

GRID = {
    'LR':        {'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
    'RF':        {'n_estimators': [100, 200, 300], 'max_depth': [5, 10, 15, None], 'min_samples_leaf': [1, 2, 5]},
    'GraphSAGE': {'lr': [1e-4, 1e-3, 5e-3], 'dropout': [0.1, 0.3, 0.5], 'hid1': [64, 128, 256]},
    'GCN':       {'lr': [1e-4, 1e-3, 5e-3], 'dropout': [0.1, 0.3, 0.5], 'hid1': [64, 128, 256]},
    'GAT':       {'lr': [1e-4, 1e-3, 5e-3], 'dropout': [0.1, 0.3, 0.5], 'heads': [2, 4, 8], 'hid_per_head': [32, 64, 128]},
}
GNN_FIXED = {'weight_decay': 1e-4}   # fixed for all GNNs, not searched
```

Grid sizes: LR 6 combinations, RF 36, GraphSAGE 27, GCN 27, GAT 81 — the GNN grids alone total 135 combinations across the three architectures.

### 14.2 Critical detail: tuning uses `fold 0`'s *in-fold* validation split, not the external evaluation year

```python
X_TUNE_TRAIN, y_TUNE_TRAIN = build_tabular_fold(TUNE_FOLD)          # fold 0's training slice
X_TUNE_VAL,   y_TUNE_VAL   = build_tabular_fold_val(TUNE_FOLD)      # fold 0's in-fold *validation* slice
```

where `build_tabular_fold_val()` mirrors `build_tabular_fold()` but pulls the `val_mask` half of `fold_masks()` instead of `train_mask` — i.e. exactly the in-fold validation concept from §3.2, not the 2021→2022 `VAL_PAIR` used for threshold tuning. **Hyperparameter selection therefore never touches the external evaluation year or either test year** — it stays entirely within fold 0's own training-year data, preserving the forward-holdout's leakage guarantees. The selection metric is PR-AUC (`average_precision_score`) on this in-fold validation slice.

For the GNNs, the grid-search training loop (`gnn_grid_search()`) mirrors `train_gnn_sequential()`'s epoch loop almost exactly — same weighted `CrossEntropyLoss`, same `ReduceLROnPlateau`, same early-stopping-on-`val_loss` pattern, same 100-epoch cap and 25-epoch patience — just run once per hyperparameter combination, on `TUNE_FOLD` only, across all three training years:

```python
for i, vals in enumerate(combos):
    hp = {**dict(zip(keys, vals)), **GNN_FIXED}
    model = ModelClass(in_ch, hid=hp['hid1'], drop=hp['dropout']).to(DEVICE)   # or hid=hp['hid_per_head'], heads=hp['heads'] for GAT
    scores = []
    for pair in TRAIN_PAIRS:
        g_ = graphs[pair].clone().to(DEVICE)
        tm, vm = fold_masks(g_, TUNE_FOLD)
        # ... train with this combo's lr/dropout, early-stop on val_loss, same as §4 ...
```

**This is a real limitation worth being explicit about**: the "best" hyperparameters are selected using only fold 0's particular train/validation split — they are not themselves cross-validated. Once selected, `BEST_PARAMS` is then reused identically across all 5 folds in the tuned model-training blocks (Blocks A–E of v3), so the final *evaluation* is still properly 5-fold (§3–§4), but the *hyperparameter choice* that all 5 folds share was informed by only one of those five folds' internal split.

### 14.3 Best hyperparameters actually found

```
    Model        Parameter    Value
       LR                C   10.0000
       RF     n_estimators  300.0000
       RF        max_depth      NaN        (i.e. None — unlimited depth)
       RF min_samples_leaf    5.0000
GraphSAGE               lr    0.0050
GraphSAGE          dropout    0.1000
GraphSAGE             hid1  128.0000
GraphSAGE     weight_decay    0.0001
      GCN               lr    0.0050
      GCN          dropout    0.1000
      GCN             hid1  256.0000
      GCN     weight_decay    0.0001
      GAT               lr    0.0050
      GAT          dropout    0.1000
      GAT            heads    8.0000
      GAT     hid_per_head   64.0000
      GAT     weight_decay    0.0001
```

Three results worth flagging specifically:

- **Tuned RF wants 300 trees and unlimited depth** (`max_depth=None`), a considerably more complex model than the fixed-default 100 trees / `max_depth=10` used in the main comparison (§13, §11.5) — note this is the *opposite direction* from the stale "300 trees, max_depth=15" print-statement bug in §11.5's main-notebook RF block; the grid search's 300 *is* real and intentional, it just happens to numerically coincide with the buggy print string's tree count from an unrelated notebook.
- **Tuned GCN wants `hid1=256`**, double the fixed default of 128 used everywhere else in this project.
- **Tuned GAT wants 8 attention heads**, double the fixed default of 4.

All three GNNs converge on the same tuned learning rate (`0.005`, five times the fixed default of `0.001`) and the same tuned dropout (`0.1`, less aggressive than the fixed default of `0.3`).

### 14.4 v2 (fixed defaults) vs. v3 (tuned) — the actual delta

```
Model          v2 PR-AUC   v3 PR-AUC   Δ PR-AUC    v2 F2   v3 F2     Δ F2
-----------------------------------------------------------------
LR                0.4360      0.4362    +0.0002   0.4830  0.4833  +0.0003
RF                0.4670      0.4822    +0.0152   0.4830  0.4561  -0.0269
GraphSAGE         0.4950      0.5033    +0.0083   0.4940  0.4900  -0.0040
GCN               0.4960      0.5029    +0.0069   0.4950  0.4891  -0.0059
GAT               0.4650      0.4909    +0.0259   0.4920  0.4953  +0.0033
```

**PR-AUC improved for all five models after tuning** — GAT gained the most (+0.0259), LR the least (+0.0002, essentially noise). **F2 did not universally improve**: it regressed for RF (−0.0269, the largest drop of any model on any metric here), GraphSAGE (−0.0040), and GCN (−0.0059), while improving slightly for LR (+0.0003) and more meaningfully for GAT (+0.0033). This is not a uniform win from tuning — a model selected by grid search on PR-AUC alone (§14.2's selection metric) can trade away F2 performance, which is exactly what happened for three of the five models. This asymmetry is itself worth stating plainly: optimising hyperparameters against one metric (PR-AUC) doesn't guarantee improvement on a different metric (F2) that this project also treats as important given the class imbalance (§15).

---

## 15. Metrics Explained

| Metric | Threshold-dependent? | Formula | Why it's here |
|---|---|---|---|
| **AUC** (ROC) | No — on raw probabilities | Area under TPR vs. FPR | Standard discrimination measure |
| **PR-AUC** | No | Area under precision-recall curve | Far more sensitive to the rare positive class — treated as primary given a sub-8% positive rate |
| **Sensitivity** (= Recall) | Yes | TP / (TP + FN) | Fraction of true bTB+ herds correctly flagged |
| **Precision** | Yes | TP / (TP + FP) | Of the herds flagged as bTB+, the fraction that actually are — the "how much do I trust a positive flag" number |
| **Recall** (= Sensitivity) | Yes | TP / (TP + FN) | Identical formula and identical concern as Sensitivity — the field's epidemiological literature says "sensitivity," the ML/classification literature says "recall." Both names appear across this project's sources; they are the same quantity. |
| **Specificity** | Yes | TN / (TN + FP) | Fraction of genuinely clear herds correctly left unflagged |
| **F1** | Yes | $2 \cdot \dfrac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ | Harmonic mean of precision and recall — balances the two equally |
| **F2** | Yes | $5 \cdot TP / (5 \cdot TP + 4 \cdot FN + FP)$ | Weights recall 4× over precision — a missed breakdown is judged worse than a false alarm |

**Why Precision matters here even though it's never reported as its own column.** `evaluate()` never computes a standalone `precision` variable (§5.4) — but Precision is exactly what's implicit inside F1 and F2, and it's the natural counterpart to Recall: Recall answers "of the real positives, how many did I catch?", Precision answers "of the herds I flagged, how many were actually right?" Under this project's ~5–8% positive rate, Precision is structurally squeezed — even a strong classifier will trigger a fair number of false positives relative to its (small) pool of true positives, which is exactly why the low absolute F1 values across every model (0.32–0.34 on the test years) reflect the difficulty of the imbalance, not weak models. This is also why PR-AUC — which plots Precision against Recall directly across every threshold — is treated as more informative than ROC-AUC for this dataset: ROC-AUC's other axis, the false-positive *rate*, is measured against the (large) negative class and stays flattering even when Precision itself is low.

**Precision vs. Specificity — easy to conflate, not the same thing.** Both involve false positives, but from opposite denominators: Specificity = TN/(TN+FP) asks "of the herds that are truly clear, how many did I correctly leave alone?" — its denominator is the negative class. Precision = TP/(TP+FP) asks "of the herds I flagged, how many were right?" — its denominator is *my own positive predictions*. With ~92–95% of herds genuinely clear in any given year, Specificity can look high (0.81–0.83 across this project's models) while Precision on the same predictions is comparatively much lower, purely because the negative class is so much larger than the positive one.

**Why AUC and PR-AUC don't depend on the threshold, and everything else does.** `evaluate()` (§5.4) computes `auc = roc_auc_score(gt, probs)` and `ap = average_precision_score(gt, probs)` directly from the raw probability array — these two functions internally sweep every possible threshold themselves to build their respective curves, so they're a property of the *ranking* the model produces, independent of any one cutoff. Sensitivity, Specificity, F1, and F2 all instead start from `pred = (probs >= thresh).astype(int)` — a single hard decision at exactly one threshold — so changing `gnn_thresh` (§6) would change all four of these numbers without moving AUC or PR-AUC by a single digit.

---

## 16. Results

### 16.1 Training years (2016–2019), mean over 5 folds

| Model | AUC | PR-AUC | Sens | Spec | F1 | F2 |
|---|---|---|---|---|---|---|
| LR | 0.806 | 0.364 | 0.661 | 0.794 | 0.242 | 0.391 |
| RF | 0.841 | 0.490 | 0.714 | 0.798 | 0.264 | 0.424 |
| GraphSAGE | 0.819 | 0.434 | 0.644 | 0.825 | 0.265 | 0.410 |
| GCN | 0.820 | 0.436 | 0.646 | 0.825 | 0.265 | 0.410 |
| GAT | 0.815 | 0.394 | 0.643 | 0.822 | 0.262 | 0.406 |

RF leads on most training-year metrics — expected, since GNNs are more regularised (dropout, weight decay, early stopping) and don't overfit the training folds as aggressively as tree ensembles.

### 16.2 Forward-holdout test years (2022–2024), mean over 5 folds

| Model | AUC | PR-AUC | Sens | Spec | F1 | F2 |
|---|---|---|---|---|---|---|
| LR | 0.847 | 0.436 | 0.717 | 0.811 | 0.325 | 0.483 |
| RF | 0.851 | 0.467 | 0.719 | 0.809 | 0.324 | 0.483 |
| GraphSAGE | 0.854 | 0.495 | 0.700 | 0.833 | 0.343 | 0.494 |
| GCN | **0.854** | **0.496** | 0.701 | **0.833** | **0.344** | **0.495** |
| GAT | 0.852 | 0.465 | 0.702 | 0.830 | 0.341 | 0.492 |

GCN and GraphSAGE lead, both at 0.854 AUC, and clearly ahead on PR-AUC and F2 — the metrics treated as primary. GAT underperforms both despite being architecturally the most expressive. All three GNNs hold a consistent specificity advantage over the tabular baselines.

### 16.3 Why test-year scores exceed train-year scores

Every model scores higher on test years than training years except RF's PR-AUC (0.490 → 0.467). This likely reflects a genuine class-balance shift: bTB+ rate rises from ~5.2% in the earliest training year to ~7.4% in the final test year, and the threshold (tuned on 2021–2022, itself at a higher positive rate than the training years) may be better calibrated to the test years' imbalance than the training years'.

### 16.4 What else the notebook produces per model (beyond the numbers above)

For every one of LR, RF, GraphSAGE, GCN, and GAT, the notebook also generates and saves, per fold-averaged result:

- A **fold-averaged confusion matrix** plot (`plot_cm()`) for each test year, row-normalised to show Sensitivity/Specificity as percentages directly on the heatmap, alongside the raw (averaged, rounded) counts.
- The same confusion-matrix plot for each of the **three training years** separately (not pooled) — six plots total per model between test and train.
- **LR and RF only:** a top-12 feature-importance bar chart, once from SHAP (`mean |SHAP value|`) and — for RF specifically — a second one from Gini importance (`feature_importances_`), explicitly kept separate because they can disagree (§11.6).
- A **bar-chart comparison across all five models**, one panel per metric (AUC, PR-AUC, Sensitivity, Specificity, F1), with error bars showing the cross-fold standard deviation, generated once for the test years (averaged across both) and once for the training years.
- **ROC curves**, one panel per test year (and separately, one panel per training year), all five models overlaid on the same axes, each curve built from that model's soft-voted (5-fold-averaged) probability array (§8.3) rather than any single fold.

All of this — every table, every plot — is generated from calls into the same two functions, `evaluate()` and `summarize_folds()` (§5.4, §8.3); nothing downstream recomputes a metric independently.

---

## 17. SMOTE Ablation Experiment

### 17.1 Motivation and model selection

The main pipeline handles imbalance via loss reweighting (§12). This ablation asks: does synthetic oversampling help on top of that, or is it redundant — or actively harmful? The architecture it's tested on isn't hardcoded — it's selected dynamically by whichever model scored highest on the two-level mean described in §8.4:

```python
best_name = max(all_model_results, key=lambda m: np.mean([all_model_results[m][p]['auc'] for p in TEST_PAIRS]))
best_auc  = np.mean([all_model_results[best_name][p]['auc'] for p in TEST_PAIRS])
```

In this project's actual run, that was **GraphSAGE**. The code branches on whichever `best_name` turns out to be:

```python
GNN_CLASSES = {'GraphSAGE': GraphSAGEModel, 'GCN': GCNModel, 'GAT': GATModel}
if best_name in GNN_CLASSES:
    smote_results, smote_train_results = run_gnn_kfold_smote(GNN_CLASSES[best_name], best_name, GNN_COLORS[best_name])
elif best_name == 'RF':
    smote_results = run_tabular_smote('RF')
else:
    smote_results = run_tabular_smote('LR')
```

— so had RF or LR scored highest instead, this same ablation would have run a *tabular* SMOTE variant instead of a graph-adapted one (§17.4).

### 17.2 `smote_augment()` — the graph-adapted SMOTE mechanism, in full

```python
def smote_augment(g, fold, random_state=42):
    """Apply SMOTE to this fold's training nodes and add synthetic nodes to graph.
    Synthetic nodes get fold_id=K_FOLDS so fold_masks always puts them in training."""
    g = g.cpu()
    train_mask, _ = fold_masks(g, fold)
    train_idx = train_mask.nonzero(as_tuple=True)[0].numpy()
    X_tr = g.x.numpy()[train_idx]
    y_tr = g.y.numpy()[train_idx]
    n_pos = int((y_tr == 1).sum())
    if n_pos < 2: return g, 0

    sm = SMOTE(random_state=random_state, k_neighbors=min(5, n_pos - 1))
    X_res, y_res = sm.fit_resample(X_tr, y_tr)
    X_syn = X_res[len(X_tr):]; y_syn = y_res[len(X_tr):]
    n_syn = len(X_syn)
    if n_syn == 0: return g, 0

    # Connect each synthetic node to its 3 nearest original training neighbours
    nn_idx = NearestNeighbors(n_neighbors=3).fit(X_tr).kneighbors(X_syn, return_distance=False)
    n_orig = g.x.shape[0]
    src_, dst_ = [], []
    for i, nbrs in enumerate(nn_idx):
        for j in nbrs:
            src_.extend([n_orig+i, int(train_idx[j])])
            dst_.extend([int(train_idx[j]), n_orig+i])

    ei_aug = torch.cat([g.edge_index, torch.tensor([src_, dst_], dtype=torch.long)], dim=1)
    ea_aug = torch.cat([g.edge_attr,  torch.ones(len(src_), 1)])
    fold_id_aug = torch.cat([g.fold_id, torch.full((n_syn,), K_FOLDS, dtype=torch.long)])
    g_aug = Data(x=torch.cat([g.x, torch.tensor(X_syn, dtype=torch.float)]),
                 edge_index=ei_aug, edge_attr=ea_aug,
                 y=torch.cat([g.y, torch.tensor(y_syn, dtype=torch.long)]))
    g_aug.fold_id = fold_id_aug
    return g_aug, n_syn
```

Several details worth being precise about, since each one is a genuine design choice with a consequence:

- **Two different, easily-conflated neighbour counts.** SMOTE's own feature-space interpolation (`imblearn.SMOTE`) uses `k_neighbors=min(5, n_pos-1)` — up to 5 nearest same-class neighbours, capped by however many positive training examples actually exist that year. This is entirely separate from the **graph-wiring** step (`NearestNeighbors(n_neighbors=3)`), which connects each newly-created synthetic node to exactly 3 nearest real training nodes. "5 neighbours" and "3 neighbours" are two different mechanisms doing two different jobs — one generates the synthetic feature vector, the other gives it graph connectivity.
- **Synthetic edges are bidirectional — the one deliberate exception to the whole project's directed-only design (§2.2).** For each synthetic node and each of its 3 nearest real neighbours, the code appends *both* `(synthetic → real)` and `(real → synthetic)` as separate directed edges (`src_.extend([n_orig+i, train_idx[j]])` and `dst_.extend([train_idx[j], n_orig+i])` in the same loop iteration). Nowhere else in this pipeline is an edge ever symmetrised.
- **Placeholder edge weight, exactly 1.0, for every synthetic edge, both directions:** `torch.ones(len(src_), 1)` — not a distance-based or interpolated weight, just a flat maximum value regardless of how close the synthetic node actually is to its chosen neighbour in feature space.
- **`fold_id_aug` assigns every synthetic node the reserved value `K_FOLDS` (5)** — which is exactly the value `fold_masks()`'s `train_mask` formula explicitly includes (`| (g.fold_id == K_FOLDS)`) and its `val_mask` formula can never match (since `val_mask` only ever equals a specific fold 0–4). This is what guarantees synthetic nodes are always trained on and never validated on, purely through the existing masking mechanism — no special-case code is needed elsewhere.
- **Augmentation happens fresh, per training year, per fold** — `smote_augment()` is called separately inside the training loop for each of the three `TRAIN_PAIRS`, so the synthetic nodes added to the 2016→2017 graph are entirely different from the ones added to 2017→2018 or 2018→2019 (different real neighbours, different interpolated features, different count), even within the same fold.

### 17.3 `run_gnn_kfold_smote()` — how it differs from the main training loop

Structurally this mirrors `train_gnn_sequential()`/`run_gnn_kfold()` (§4) closely, with three specific differences:

```python
for pair in TRAIN_PAIRS:
    g_orig = graphs.get(pair)
    g_aug, n_syn = smote_augment(g_orig, fold)      # ← only the TRAINING graph is augmented
    gd = g_aug.to(DEVICE)
    train_mask, val_mask = fold_masks(gd, fold)      # same fold_masks() call, now sees the K_FOLDS-tagged synthetic nodes
    # ... identical weighted-CE training loop as §4, just on g_aug instead of g_orig ...

# Threshold tuning on val year (ORIGINAL graph, no augmentation)
gv = graphs[VAL_PAIR].to(DEVICE)
# ... identical to §6 ...

# Evaluate on test years (ORIGINAL graphs, no synthetic nodes)
for pair in TEST_PAIRS:
    gt_ = graphs[pair].to(DEVICE)
    # ... identical to §8 ...
```

1. Only the three **training-year** graphs ever get passed through `smote_augment()`. The evaluation year and both test years are the exact same untouched `graphs[VAL_PAIR]` / `graphs[pair]` objects used by every other model in this project — synthetic nodes never appear anywhere except inside a training epoch's forward pass.
2. The per-year loss weight (`n_neg/n_pos`) is computed **after** augmentation, from `gd.y[train_mask]` on the already-oversampled graph — so `n_pos` here includes both real and synthetic positive nodes, making `pw` smaller (a weaker correction) than the main run's `pw` would have been on the same year's real data alone. This is the central confound noted in §17.5.
3. Everything downstream of training — threshold tuning (§6) and test-year scoring (§8) — is otherwise byte-for-byte the same code path as every other model in this project. The SMOTE variant isn't evaluated differently; only what it was *trained on* differs.

### 17.4 Tabular SMOTE for LR/RF — a separate, simpler function

```python
def run_tabular_smote(model_type):
    fold_results = {pair: [] for pair in TEST_PAIRS}
    for fold in range(K_FOLDS):
        X_TRAIN, y_TRAIN = build_tabular_fold(fold)
        sm = SMOTE(random_state=42, k_neighbors=min(5, int((y_TRAIN==1).sum())-1))
        X_sm, y_sm = sm.fit_resample(X_TRAIN, y_TRAIN)
        if model_type == 'LR':
            mdl = LogisticRegression(max_iter=1000, random_state=42, C=1.0)   # NB: no class_weight='balanced'
            ...
        else:  # RF
            mdl = RandomForestClassifier(100, max_depth=10, random_state=42, n_jobs=-1)   # NB: no class_weight='balanced'
            ...
```

This has no graph-wiring step at all — it's plain feature-space SMOTE on the tabular training matrix, since LR/RF never see graph structure to begin with. **Both the LR and RF instantiations here explicitly omit `class_weight='balanced'`**, which every other LR/RF fit in this project includes (§11.5). This isn't an oversight so much as it is *the* confound: these tabular SMOTE variants swap out loss/class reweighting for oversampling entirely, rather than testing oversampling as an addition on top of reweighting — a different, less controlled comparison than the GNN version, which at least keeps weighted cross-entropy in the loop (just weakened, per §17.3's point 2).

### 17.5 Results

| Test year | Metric | GraphSAGE | +SMOTE | Δ |
|---|---|---|---|---|
| 2022–2023 | AUC | 0.850 | 0.737 | −0.113 |
| 2022–2023 | PR-AUC | 0.483 | 0.161 | −0.322 |
| 2022–2023 | Sens | 0.691 | 0.683 | −0.008 |
| 2022–2023 | Spec | 0.833 | 0.704 | −0.129 |
| 2022–2023 | F2 | 0.484 | 0.380 | −0.104 |
| 2023–2024 | AUC | 0.859 | 0.733 | −0.126 |
| 2023–2024 | PR-AUC | 0.507 | 0.167 | −0.340 |
| 2023–2024 | Sens | 0.708 | 0.698 | −0.010 |
| 2023–2024 | Spec | 0.833 | 0.692 | −0.141 |
| 2023–2024 | F2 | 0.504 | 0.390 | −0.114 |

This exact table is produced by a dedicated comparison cell that prints both models' rows side by side per test year, plus an explicit delta row:

```python
delta_auc = smot['auc'] - orig['auc']
delta_f2  = smot['f2']  - orig['f2']
```

### 17.6 Interpretation, and the two confounds stacked on top of it

Sensitivity barely moves (−0.008 to −0.010) while specificity collapses (−0.129 to −0.141) and PR-AUC roughly halves. This pattern — stable recall, collapsing precision-side performance — indicates the SMOTE'd model became **systematically over-eager to predict TB+**, rather than simply becoming noisier. A plausible mechanism: the model learns to associate the artificial local structure around synthetic nodes (real neighbours, but a uniform placeholder edge weight of 1.0 that doesn't reflect true movement volume) with TB+ status — an association that doesn't transfer to the real, differently-structured test-year graphs.

Two confounds mean this negative result should be read as suggestive rather than definitive:

1. **Weaker reweighting, not "reweighting plus oversampling."** As noted in §17.3, the loss weight computed after augmentation is smaller than it would have been on the real data alone — so the comparison is really "full loss reweighting" vs. "partial loss reweighting plus oversampling," not "loss reweighting alone" vs. "loss reweighting plus oversampling."
2. **Selection by mean AUC, not the project's own primary metrics.** §17.1's `best_name` is chosen by mean test AUC — but this project treats PR-AUC and F2 as more operationally relevant given the class imbalance (§15), and GCN leads marginally on both of those. Had the selection criterion been PR-AUC instead, GCN — not GraphSAGE — would have been the architecture put through this ablation, and this negative result has not been separately confirmed for GCN or GAT.

**Conclusion, with both caveats attached: the weighted cross-entropy loss already handles this dataset's imbalance adequately; oversampling on top, at least in this implementation, introduces noise rather than signal.**

---

## 18. Comparison with Prior Work

| Study | Country | Approach | AUC | Sensitivity | Notes |
|---|---|---|---|---|---|
| **This paper** | Ireland | LR, RF, GraphSAGE, GCN, GAT | 0.847–0.854 | RF: 71.9% | Forward holdout, 2022–2024 |
| Tratalos et al. (2023) | Ireland | Logistic regression, ICC movement-network summary | 0.78 | not reported | Best model (Counties Model) uses county as a variable; direct movement (ICC step 1) mattered most, deeper chain steps didn't help; never reports sensitivity/specificity/PR-AUC anywhere in the paper |
| Stanski et al. (2021) | Great Britain | Gradient boosted trees (best of 4 ML methods) | 0.907 | 61.3%→67.6% | Top predictor was the **concurrent SICCT result itself** — a different task (augmenting an existing test) rather than a pre-test risk model |
| Romero et al. (2020) | England | Decision tree (explanatory) | — | — | Risk-factor study, not a single-headline-AUC breakdown predictor |
| Romero et al. (2021) | England | Random forest vs. LASSO | 0.91 (RF, England) | — | RF wins balanced accuracy in 3 of 4 risk areas; evaluated via random 80:20 split within a single year (2016), not a temporal holdout — an easier setup than this paper's or Stanski's |
| Wood et al. (2026) | GB (genetics) | GNN on pathogen whole-genome distance | — | — | Only prior GNN+bTB work, but predicts genetic relatedness between hosts, not herd-level breakdown risk — a distinct task |

**Reading the comparison honestly:** this paper's AUCs sit between Tratalos (0.78) and Stanski (0.907). The gap to Stanski is explainable rather than damning — their model's top feature is the current SICCT result, so it's solving an easier, augmentation task rather than a pre-test prediction task. Neither Tratalos nor Stanski report PR-AUC or F-scores at all, so the comparison table necessarily leaves those cells blank for prior work — a real limitation of cross-study comparison, not an oversight.

---

## 19. Design Decision Justifications

**Forward holdout over random k-fold.** A random split would let a model trained partly on 2023 data validate against 2018 outcomes — information that would not exist at real prediction time. The forward-holdout protocol (train 2016–19, validate 2021–22, test 2022–24) guarantees no future information ever informs an earlier decision.

**Sequential fine-tuning over pooling all training years.** bTB risk doesn't reset annually — a herd or region high-risk in 2017 is probably still high-risk in 2018. Sequential fine-tuning lets each year's model start from the previous year's learned state rather than treating 2016, 2017, and 2018 as an undifferentiated pool, which would discard that temporal structure. The Adam optimiser is still reset each year specifically to stop *stale gradient momentum* (not weights) from one year skewing updates on the next — the momentum reset and the weight carry-forward are two independent choices, not a single "reset everything" or "carry forward everything" decision.

**Directed, never-symmetrised edges.** A trade from herd A to herd B is fundamentally different, epidemiologically, from a trade B→A — the receiving herd is the one exposed to incoming infection risk. Symmetrising the graph would erase that distinction and let a herd's risk be influenced by herds it only ever *sold to*, which is not how disease actually moves along the trade. (The SMOTE ablation's synthetic edges are the sole deliberate exception, §17.2 — a pragmatic connectivity-generation choice for synthetic data, not a change to the real-data graph's semantics.)

**Weighted loss as the primary imbalance strategy, SMOTE as a tested alternative.** Loss reweighting requires no synthetic data and no assumptions about feature-space interpolation being epidemiologically meaningful. SMOTE was tested specifically to check whether it adds anything on top — the ablation (§17) shows it doesn't, validating loss reweighting as the right default rather than an untested assumption.

**Multicollinearity thresholds (|r| > 0.8, VIF > 10).** These are conventional statistical thresholds for detecting redundant predictors; applied uniformly and automatically before any model sees the data, so the same 18 features enter every architecture identically. VIF specifically computed via `sklearn.LinearRegression` rather than `statsmodels`, purely to avoid a second dependency for one diagnostic (§10.2).

**Youden's J for threshold selection.** A simple, standard, unbiased way to pick an operating point without assuming a specific cost ratio between false negatives and false positives. Its limitation — treating the two error types as equally costly — is explicitly acknowledged and proposed as a direction for future work (§21), since a missed breakdown arguably costs more than a false alarm.

**Identical 5-fold splits across all five models.** Ensures that any measured performance difference between models reflects the models themselves, not which herds happened to land in which fold. LR and RF read `g.x[mask]` through the same `fold_masks()` call the GNNs use, rather than drawing an independent split.

**Keeping GraphSAGE despite its inability to use edge weights.** This is a deliberate feature of the comparison, not an oversight — including an architecture that structurally *cannot* see movement volume lets the experiment ask whether topology alone (who trades with whom) carries most of the signal, independent of how much they trade.

**Grid-search hyperparameter tuning on a single fold, not all five.** A full 5-fold grid search across 135+ GNN hyperparameter combinations would be prohibitively expensive; tuning on fold 0 only, then reusing the winning configuration across all 5 folds for final evaluation, is a standard cost/rigor tradeoff — but it does mean the chosen hyperparameters reflect one particular training/validation split, not a cross-validated hyperparameter choice (§14.2).

---

## 20. Limitations

- No catastrophic-forgetting safeguard across the sequential fine-tuning years, beyond the early-stopping checkpoint mechanism.
- GraphSAGE cannot use edge weights at all, complicating interpretation of its strong performance.
- The SMOTE ablation was run only on GraphSAGE (selected by mean AUC, not PR-AUC/F2), unconfirmed for GCN/GAT — and even for GraphSAGE, the result is confounded by a weakened loss-reweighting correction post-oversampling (§17.6).
- Single national dataset, single time window — Ireland, 2016–2024.
- Non-cattle transmission (badgers, deer) is not modelled at all.
- The main comparison run uses fixed hyperparameter defaults, not the tuned values from §14 — and even those tuned values were selected on a single fold (§14.2, §19), not cross-validated.
- Grid-search tuning improved PR-AUC for every model but regressed F2 for three of the five (RF, GraphSAGE, GCN) — hyperparameter tuning against one metric doesn't guarantee improvement on another metric this project also treats as important (§14.4).
- GNN weight initialisation is not separately seeded (§22) — exact reproducibility not guaranteed for the three GNNs.
- Youden's J treats false negatives and false positives as equally costly.
- The SMOTE ablation's synthetic edges use a placeholder weight (1.0), not a realistic movement-volume distribution, and are the only bidirectional edges in an otherwise strictly directed graph.
- 2019's `edge_weight` values are derived from the *average* of 2018 and 2020 movement counts for the 43.1%/30.0% of edges that persisted across both years — not anything observed in 2019 itself (§9.5).
- 2020 is entirely absent as a label year, and `animal_test_2020` is missing as a source file outright, not merely disrupted (§9).
- A real (if cosmetic) discrepancy exists in the main notebook's own console output: the RF block's progress message prints "300 trees, max_depth=15" while the model actually trained uses 100 trees and `max_depth=10` (§11.5) — worth knowing if anyone cross-references a printed log against the reported results.

---

## 21. Future Work

- Graph-aware oversampling with realistic synthetic edge weights (proper GraphSMOTE), separating the effect of oversampling from unrealistic connectivity, and without the loss-reweighting confound noted in §17.6.
- Extend the SMOTE ablation to GCN and GAT, and re-select the ablation candidate by PR-AUC/F2 rather than mean AUC.
- Alternative threshold-selection methods — F2-maximising or an explicit cost-ratio between a missed breakdown and a false alarm.
- A full 5-fold hyperparameter search, rather than tuning on a single fold (§14.2) and reusing the result across all five — particularly worth revisiting for GAT given its underperformance on PR-AUC in the main run, and given that grid search already found a considerably larger head count (8, vs. the fixed default's 4) improves it.
- Reconcile the tuning objective with the project's own primary metrics — §14's grid search selects by PR-AUC alone, which measurably regressed F2 for three of five models (§14.4); a multi-objective or F2-aware search would avoid trading away a metric this project otherwise treats as important.
- A controlled edge-weight ablation — GCN with and without edge weights on otherwise identical graphs — to isolate whether movement volume genuinely adds little signal.

---

## 22. Reproducibility Notes

- **Random seed:** fixed at 42 for `StratifiedKFold` (both the main 5-fold split and every `smote_augment()` call), logistic regression, random forest, and SMOTE (`imblearn.SMOTE(random_state=42)` in both the graph-adapted and tabular variants).
- **GNN initialisation is not separately seeded** — GraphSAGE, GCN, and GAT each start every run from different random weights. Cross-fold standard deviations are small (≤0.002 AUC for most models), so headline rankings are unlikely to be affected, but exact reproducibility isn't guaranteed for the three GNNs.
- **Hardware:** Apple Silicon via PyTorch's MPS backend, with automatic fallback to CUDA then CPU (`torch.backends.mps.is_available()` checked first, then `torch.cuda.is_available()`), so the notebook runs unmodified on most machines.
- **Batching:** full-batch throughout — the entire graph passes through the model in one forward pass per epoch (§4), not mini-batches.
- **Checkpointing:** within each training year, the checkpoint with the lowest in-fold validation loss is retained (not necessarily the final epoch), and that checkpoint's weights carry forward into the next training year.
- **Explicit memory management:** GPU/MPS-resident graphs are deleted (`del gd; gc.collect()`) and the MPS cache emptied (`torch.mps.empty_cache()`) immediately after each training year and each evaluation pass, since only one graph is meant to be device-resident at a time — a practical necessity given the largest single graph (the 2021→2022 evaluation year, §6.1) has over 640,000 edges.
- **The v3 grid-search notebook is not the source of this project's headline results.** The main comparison (§16) uses the fixed hyperparameters in §13; §14's tuned results are a separate, later experiment layered on top, kept in its own notebook rather than replacing the original run.
