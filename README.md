# AI Methods for Business — final assignment

**Business question:** can a film distributor predict, *before release*, whether a film
will earn back its production budget (worldwide gross ≥ 2 × production budget)?

| | Sub-question |
|---|---|
| **SQ1** | How well does the critics' score alone predict success? |
| **SQ2** | How much better with film details + critic review text? |
| **SQ3** | Which details and review themes drive the prediction? |
| **SQ4** | What would need to change for a predicted flop to become a success? |

## Pipeline

| Notebook | Does | Status |
|---|---|---|
| `1_cleaning_merging_EDA.ipynb` | load, merge, clean, split 70/15/15, EDA on train only | done, run |
| `2_feature_engineering.ipynb` | new features, encoding, scaling, Hugging Face embeddings, SVD | done, run |
| `3_modelling.ipynb` | shared helpers (0.1), baseline (SQ1), random forest + neural network (SQ2), evaluation, selection, business value (SQ5) | baseline **done**, rest to do |
| `4_explainability.ipynb` | SHAP + counterfactuals on the winning model | not started |

Run notebooks 1 and 2 in order before 3. **New to the project? Open `3_modelling.ipynb` and read the "Start here" cell at the top** — it explains the run order, the shared helper functions and what not to touch. Kernel: the `py311` conda environment
(`/opt/anaconda3/envs/py311`) — it has sentence-transformers, torch and Keras 3.

## The feature files

All produced by notebook 2 into `features/`. Every row is one film; `id_movie` is the
key, `split` says `train` / `val` / `test`, `earned_back` is the target (1 = earned back
2× the budget). Row order is identical across files, so they can be joined on position.

| File | Rows × cols | Features | Use for |
|---|---|---|---|
| `sq1_baseline.csv` | 3359 × 4 | critic score only | SQ1 baseline |
| `sq2_details.csv` | 3359 × 68 | 65 film details, no text | random forest without text |
| `sq2_details_text.csv` | 3359 × 168 | 65 details + 100 text components | random forest with text, neural network |
| `readable_features.csv` | 3359 × 32 | same details in **real units** | SHAP labels, counterfactuals |
| `scaling_values.csv` | 5 rows | median / mean / std per numeric column | re-encoding a changed value |
| `review_embeddings.npy` | 85180 × 384 | raw sentence embeddings (131 MB) | BERTopic, regeneration |

**Split sizes:** 2351 train / 504 validation / 504 test, stratified — success rate 0.51
in all three.

### The 165 features in `sq2_details_text.csv`

| Block | Columns | Notes |
|---|---|---|
| Numeric | `critic_score_prerelease`, `n_critic_reviews`, `runtime`, `month_sin`, `month_cos` | missing filled with the **training** median, then standardised with the **training** mean/std |
| Age rating | 8 × `rating_*` | one-hot; categories with < 15 training films → `rating_Other` |
| Studio | 29 × `studio_*` | one-hot; same rule → `studio_Other` |
| Flags | `has_reviews` | 1 if the film has at least one pre-release critic review |
| Genre | 22 × `genre_*` | multi-label (a film can have several), rare genres → `genre_Other` |
| Text | 100 × `text_svd_*` | SVD of averaged MiniLM review embeddings, then standardised |

### Hugging Face transformer (assignment task 2a)

`sentence-transformers/all-MiniLM-L6-v2` embeds each of the 85,180 pre-release critic
reviews into 384 dimensions (normalised). Reviews are short — median 26 words, 95% under
52 — so nothing is truncated by the model's 256-token limit. The embeddings of a film's
reviews are averaged into one vector per film; films with no pre-release review get
zeros and are flagged by `has_reviews`.

### Matrix decomposition (assignment task 3)

`TruncatedSVD` reduces the 384 averaged embedding dimensions to 100 components,
explaining 79.4% of the variance. Fitted on training films only, then applied to
validation and test.

## Rules that must not be broken

1. **Everything learned from data was learned on the training films only** — medians,
   means, standard deviations, the list of common studios and ratings, the SVD. Verified:
   each feature has mean 0 and std 1 on train, and *not* on test.
2. **Do not rescale.** The columns are already standardised. Re-fitting a scaler on
   train + validation leaks information.
3. **The test set is opened once**, in section 6 of notebook 3, after every
   hyperparameter is fixed.
4. **No leakage columns.** `metascore`, `userscore`, `awards`, budget and box office are
   not features. Critic reviews published on or after release were removed in notebook 1,
   and the critic score was recomputed from what remained.

### Known limitation to mention in the video

Review dates only exist from 2010 onwards, so for older films the "published before
release" test cannot be applied. Undated reviews are kept
(`KEEP_UNDATED_REVIEWS = True`); dropping them would delete every review of every
pre-2010 film and turn `n_critic_reviews = 0` into a proxy for "old film".

## Using the files

The shared helpers live in **section 0.1 of `3_modelling.ipynb`**. Run sections 0–2
first; everything below them depends on it.

```python
data = load_data("sq2_details_text")
data["X_train"], data["y_train"]      # 2351 x 165, fit on these
data["X_val"],   data["y_val"]        # choose your settings on these
data["X_test"],  data["y_test"]       # open once, at the very end
data["ids_test"]                      # id_movie, to join budget/gross for SQ5

best = tune(model, grid, data)        # grid search on our own train/validation split
proba = best.predict_proba(data["X_val"])[:, 1]
score_model(data["y_val"], proba)     # accuracy, precision, recall, f1, roc_auc
compare(results_val)                  # all models in one table

plot_confusion(y_true, proba, "name")
plot_roc({"name": (y_true, proba)})
plot_loss(history)                    # neural network, train vs validation per epoch
```

X is a pandas table, so `X_train.columns` gives the feature names (useful for the
random forest's `feature_importances_` and for SHAP). Keras needs plain numbers:
pass `X_train.to_numpy()`.

Counterfactuals (SQ4) use `encode_readable`, in section 8 of the same notebook. Copy
that cell into notebook 4 — it is the only code both notebooks need.

```python
readable = pd.read_csv("features/readable_features.csv")
changed = readable.loc[[0]].copy()
changed["release_month"] = 6          # what if it came out in June?
x = encode_readable(changed, text_features=data["X_test"].to_numpy()[0, 65:])
```

## Still to do

- [x] **Notebook 3, section 3**: baseline (logistic regression on the pre-release
      critic score) with written justification, grid search over `C` and `class_weight`.
- [ ] **Notebook 3**: random forest on `sq2_details` *and* `sq2_details_text`, neural
      network with train/validation loss curves, grid search for both, test-set
      evaluation, model selection, and the SQ5 business-value analysis in section 8.
- [ ] **Notebook 4**: SHAP and counterfactuals on the winning model, with interpretation.
- [ ] **Bonus (do last).** At least one bonus is needed for the top level of the
      45-point "model artifacts" criterion. Either:
      BERTopic review themes (notebook 3 section 10 — needs `bertopic`, `umap-learn`,
      `hdbscan`), or the cheaper cluster analysis with k-means on existing features.
      **Decided:** the themes sit *beside* the models, not inside them — the random
      forest and neural network train on `sq2_details_text.csv` and never need
      refitting, and SHAP labels the text features `text_svd_*`.
- [ ] **Authorship markings** — required by module guide 2.3 and the rubric. Every
      section needs the name of who wrote it, and LLM-assisted code must be marked.
      Currently only placeholders.
- [ ] **Slides + ≤ 10 minute video** (over 10 minutes = automatic fail).
- [ ] Install `shap` and `dice-ml` in the `py311` environment for notebook 4, plus
      `bertopic`, `umap-learn` and `hdbscan` only if the BERTopic bonus is done.
- [ ] Exclude `features/review_embeddings.npy` (131 MB) from the submission zip — it is
      regenerated automatically by notebook 2 when missing.

### Optional quick win

The studio one-hot columns still contain duplicate names for the same company:
`studio_Warner Bros.` / `studio_Warner Bros. Pictures`, and `studio_Lions Gate Films` /
`studio_Lionsgate`. Merging them in notebook 2 would strengthen a feature the EDA found
to be one of the stronger ones.

---
**Deadline:** 18 December 2026, 23:59 — zip (notebooks), .ppt and video on Brightspace.
