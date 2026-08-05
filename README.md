# bTB GNN Architecture Comparison

Predicting bovine TB (bTB) breakdowns in Irish cattle herds by comparing tabular baselines against graph neural networks that see the cattle-movement network as graph structure.

**Authors:** Razvan Gorea, Adityatanaji Dhayagude — DCU School of Computing

Five models — Logistic Regression, Random Forest, GraphSAGE, GCN, GAT — are trained and evaluated under an identical, leakage-controlled, forward-holdout protocol, to test whether herd-to-herd trading relationships carry predictive signal beyond herd-level features alone.

For the full mechanics (masking, training loop, threshold tuning, SMOTE ablation internals, reproducibility notes) see [`Python Notebooks/Technical_Documentation.md`](Python%20Notebooks/Technical_Documentation.md) — this README is the overview, that file is the deep dive.

## Repository structure

| File | Purpose |
|---|---|
| [`duckdb_file.py`](Python%20Notebooks/duckdb_file.py) | Builds `btb.duckdb` from raw CSVs: schema, per-year loads, aggregation views (`vw_node_features`, `vw_labels`, `vw_edges`) |
| [`EDA.ipynb`](Python%20Notebooks/EDA.ipynb) | Exploratory analysis of herd composition, TB status, and movement data; also derives the synthetic 2019 edge set (anonymised source data that year) |
| [`main_notebook.ipynb`](Python%20Notebooks/main_notebook.ipynb) | The main experiment: builds all graphs, trains and evaluates LR/RF/GraphSAGE/GCN/GAT under 5-fold CV, runs the SMOTE ablation |
| [`experiment_with_multicollinearity.ipynb`](Python%20Notebooks/experiment_with_multicollinearity.ipynb) | Correlation/VIF analysis behind the `DROP_FEATURES` list used in the main run |
| [`experiment_with_gridsearch.ipynb`](Python%20Notebooks/experiment_with_gridsearch.ipynb) | Hyperparameter grid search (single-fold tuning, evaluated separately from the headline results) |
| [`Technical_Documentation.md`](Python%20Notebooks/Technical_Documentation.md) | Line-by-line documentation of every mechanism above: graph construction, masks, training loop, thresholding, SMOTE, limitations, prior-work comparison |

## Data availability

Raw herd, movement, and test data (from Ireland's cattle-tracing system) are not included in this repository — they're restricted-access agricultural records, not public data. `duckdb_file.py` documents the exact schema and transformations expected; running the pipeline requires access to the source CSVs (`herd_number_YYYY.csv`, `herd_status_YYYY.csv`, `animal_test_YYYY.csv`, `animal_move_YYYY.csv`) placed where `duckdb_file.py` expects them.

## Experimental design

| Phase | Year pairs | Purpose |
|---|---|---|
| Train | 2016→2017, 2017→2018, 2018→2019 | 5-fold CV over all labelled nodes |
| Validation | 2021→2022 | Youden's J threshold tuning, no retraining after this |
| Test | 2022→2023, 2023→2024 | Completely unseen, evaluated once per fold |

Guarantees enforced throughout:
- No temporal leakage: models never see 2022+ data during training.
- Train-only normalisation: global feature mean/std computed from training years only, applied to val/test without refitting.
- Same 5 stratified folds for every model: LR, RF, and all three GNNs are compared on identical splits, so results report mean ± std rather than a single run.
- Fair threshold comparison: every model's decision threshold is tuned via Youden's J on the same 2021→2022 validation set.
- Multicollinearity remediation: `DROP_FEATURES` removes 4 features with |Pearson r| > 0.8 or VIF > 10 (e.g. `feat_pct_dairy` correlates -0.953 with `feat_pct_beef`; `cattle_number` has VIF=53.6) before any model is trained, so correlated inputs don't destabilize LR's coefficients or SHAP attribution.

## Data pipeline

Herd-year node features, trading-relationship edges, and TB labels are pulled per year pair from a DuckDB database (`btb.duckdb`, via `vw_node_features`, `vw_edges`, `vw_labels`) and assembled into PyTorch Geometric `Data` graphs (`build_graph()`).

## Models compared

- Block A/B, LR/RF baselines: tabular-only, no graph structure. SHAP (`LinearExplainer` / `TreeExplainer`) computed per fold on the validation set.
- Block C, GraphSAGE (`SAGEConv` mean aggregation, 128→64→2): samples random neighbours, so it scales without keeping the full adjacency in memory. Trained sequentially across the three training years per fold (`train_gnn_sequential()`).
- Block D, GCN (`GCNConv`, 128→64→2): aggregates all neighbours with fixed degree-normalised weights. Transductive, needs the full graph present.
- Block E, GAT (`GATConv`, 4 heads, 256→64→2): learns per-edge attention weights, motivated by the idea that not all trading partners carry equal transmission risk.

All GNNs share the same 5-fold CV harness (`run_gnn_kfold()`), weighted cross-entropy loss for class imbalance (~18:1 negative:positive), and early stopping on validation loss.

## Block F, SMOTE augmentation

The best model by mean test AUC is re-run with SMOTE oversampling of TB+ training nodes. For GNNs, synthetic nodes are added to the graph and wired to their 3 nearest real-node neighbours (`smote_augment()`, a simplified GraphSMOTE). This is a deliberate fix for the naive-SMOTE failure mode where synthetic nodes with zero edges get zero message-passing signal. For LR/RF, standard `imblearn.SMOTE` is applied to the tabular training set.

## Results (forward holdout, test years 2022-2024, mean over 5 folds)

| Model | AUC | PR-AUC | Sensitivity | Specificity | F1 | F2 |
|---|---|---|---|---|---|---|
| LR | 0.847 | 0.436 | 0.717 | 0.811 | 0.325 | 0.483 |
| RF | 0.851 | 0.467 | 0.719 | 0.809 | 0.324 | 0.483 |
| **GraphSAGE** | **0.854** | **0.495** | 0.700 | 0.833 | 0.343 | 0.494 |
| GCN | 0.854 | 0.496 | 0.701 | 0.833 | 0.344 | 0.495 |
| GAT | 0.852 | 0.465 | 0.702 | 0.830 | 0.341 | 0.492 |

GraphSAGE was selected as best model (mean AUC 0.854, tied with GCN but higher PR-AUC). Its SMOTE-augmented variant was then tested and came out clearly worse:

| Test year | Model | AUC | PR-AUC | Δ AUC |
|---|---|---|---|---|
| 2022→2023 | GraphSAGE | 0.850 | 0.483 | n/a |
| 2022→2023 | GraphSAGE+SMOTE | 0.737 | 0.161 | -0.113 |
| 2023→2024 | GraphSAGE | 0.859 | 0.507 | n/a |
| 2023→2024 | GraphSAGE+SMOTE | 0.733 | 0.167 | -0.126 |

Train-set scores (same models, evaluated on their own training years) run higher across the board than the forward-holdout test scores above. That's expected, and reads as an overfitting/temporal-drift signal rather than a model-ranking result, so it's kept in a separate section of the notebook.

## Key findings

- GNNs beat tabular baselines, but only marginally. GraphSAGE and GCN edge out RF/LR by about 0.003 to 0.007 AUC and a meaningfully higher PR-AUC (0.495 vs 0.436 to 0.467). That suggests the movement network carries some predictive signal beyond herd-level features, but it's not a dramatic gain.
- GraphSAGE and GCN are statistically indistinguishable here (0.854 vs 0.854 AUC). Random neighbourhood sampling and fixed degree-normalised aggregation perform equivalently on this graph.
- GAT underperforms both despite being the most expressive architecture. Learned attention over trading partners didn't pay off here, at least not at this scale of data and labels.
- SMOTE hurts GNN performance even with the edge-synthesis fix. Despite giving synthetic minority nodes real k-NN edges (fixing the zero-edge problem), GraphSAGE+SMOTE loses about 0.12 AUC and 0.34 PR-AUC against the unmodified model. The class-imbalance handling already built into the training loop (weighted cross-entropy) appears sufficient on its own; oversampling on top of it introduces noise rather than signal.
- Small standard deviation across folds (≤0.002 AUC for most models) indicates results are stable to which labelled nodes land in train vs. validation, not an artifact of a lucky random seed.

## Comparison with prior work

| Study | Country | Approach | AUC | Notes |
|---|---|---|---|---|
| **This project** | Ireland | LR, RF, GraphSAGE, GCN, GAT | 0.847–0.854 | Forward holdout, 2022–2024 |
| Tratalos et al. (2023) | Ireland | Logistic regression, movement-network summary | 0.78 | Best model uses county as a variable |
| Stanski et al. (2021) | Great Britain | Gradient boosted trees | 0.907 | Top predictor was the concurrent SICCT test result — a different task (augmenting an existing test, not pre-test risk) |
| Romero et al. (2021) | England | Random forest vs. LASSO | 0.91 (RF) | Random 80:20 split within one year — an easier setup than a temporal holdout |

Full table and discussion in [`Technical_Documentation.md § 18`](Python%20Notebooks/Technical_Documentation.md).

## Limitations

- GraphSAGE cannot use edge weights at all, complicating interpretation of its strong performance.
- The SMOTE ablation was run only on GraphSAGE, unconfirmed for GCN/GAT.
- Single national dataset, single time window — Ireland, 2016–2024.
- Non-cattle transmission (badgers, deer) is not modelled.
- Youden's J treats false negatives and false positives as equally costly.

Full list in [`Technical_Documentation.md § 20`](Python%20Notebooks/Technical_Documentation.md).

## Requirements

- Python, DuckDB, PyTorch + PyTorch Geometric, scikit-learn, imbalanced-learn (SMOTE), SHAP, pandas/numpy.
- `duckdb_file.py` builds `btb.duckdb` from source CSVs (not included — see [Data availability](#data-availability)); the notebooks read from that database.

## License

MIT — see [LICENSE](LICENSE).
