# AI for Business: Film Success Prediction

This project investigates whether a film distributor can predict, before a film is released, whether it will earn back its production budget. It combines Metacritic film details and critic reviews with box-office and production-budget data, then compares predictive models and explains their business implications.

## Prediction target

The target is `earned_back = 1` when worldwide box office is at least **2× the production budget**. This is a practical screening rule, not a measure of actual profit: the available data does not account for marketing costs, distribution terms, or the share of ticket revenue retained by cinemas.

The project is designed to avoid using information that would only be known after release. Critic reviews are filtered to those published before the earliest known release date, and model preprocessing is fitted using training data only.

## Project workflow

Run the current workflow in this order, executing each notebook from top to bottom:

1. [`phase1_cleaning_merging_eda.ipynb`](./phase1_cleaning_merging_eda.ipynb) — cleans and matches the source tables, filters pre-release reviews, creates the target, assigns a stratified train/validation/test split, explores the training data, and exports phase-one tables.
2. [`phase2_feature_engineering.ipynb`](./phase2_feature_engineering.ipynb) — encodes film details and critic-review text into model-ready feature tables. It can also derive named review themes with BERTopic.
3. [`phase3_modelling.ipynb`](./phase3_modelling.ipynb) — compares a critic-score baseline, random forests, and a neural network; evaluates the selected model; and includes business-value, calibration, feature-importance/SHAP, counterfactual, and topic analyses.
The numbered notebooks (`1_cleaning_merging_EDA.ipynb`, `2_feature_engineering.ipynb`, and `3_modelling.ipynb`) are an earlier workflow version. The `phase1`–`phase3` notebooks above are the current project path.

## Data

Phase 1 expects these source workbooks in the repository root:

- `metaClean43Brightspace.xlsx` — film metadata and Metacritic scores.
- `ExpertReviews.xlsx` — critic reviews, scores, and publication dates.
- `sales.xlsx` — production budgets, box-office figures, and release information.

These source workbooks and generated CSV files are excluded from Git by [`.gitignore`](./.gitignore). They must be available locally to run the workflow; the notebooks do not download them.

The notebooks create intermediate tables such as `movies_merged.csv`, `movies_clean.csv`, and `reviews_prerelease.csv`, plus model inputs and cached text features under `features/`. Phase 2 uses the pretrained `sentence-transformers/all-MiniLM-L6-v2` model; if embeddings are not already cached, it downloads the model and computes review embeddings. BERTopic is controlled by the `USE_BERTOPIC` setting in phase 2.

## Running the notebooks

Use a Jupyter environment with Python and the notebook dependencies installed. The notebooks use pandas, NumPy, Matplotlib, scikit-learn, and openpyxl; phase 2 additionally uses sentence-transformers, PyTorch, and (when enabled) BERTopic, UMAP, and HDBSCAN; phase 3 uses Keras with its PyTorch backend, joblib, and SHAP.

For example, install the dependencies in an isolated environment with:

```bash
pip install jupyterlab numpy pandas matplotlib scikit-learn openpyxl \
  sentence-transformers torch keras joblib shap bertopic umap-learn hdbscan
```

Then launch JupyterLab from the project directory, select that environment's kernel, and run the three current phase notebooks in order. Phase 2 may take several minutes when generating embeddings or review topics. Phase 3 performs cross-validation searches and can take substantially longer.

## Evaluation approach

The cleaned data is split once into approximately 70% training, 15% validation, and 15% test films, stratified by the target with a fixed random seed. The same saved split is reused in later phases. Models are tuned without using the held-out test set; the test set is reserved for final comparison. ROC AUC is the primary ranking metric, with accuracy, precision, recall, F1, confusion matrices, and business-value analyses also reported.

Because the split is random rather than time-based, the evaluation estimates performance on held-out films from the same dataset—not necessarily on future releases. The 2×-budget target is also only a proxy for commercial success, not profitability.
