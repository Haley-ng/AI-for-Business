# AI for Business: Will a Company Earn Back Its Budget?

Final assignment for *AI Methods for Business*.

**The question:** can a film distributor predict, before a film comes out, whether it will
make back at least **2 times its budget** at the box office?

We use film details from Metacritic, critic reviews written before release, and box-office
and budget data. We compare several models, test the best one, explain what drives its
predictions, and show what it would be worth to a distributor.

## The notebooks

Run them in this order, each from top to bottom:

1. **`phase1_cleaning_merging_eda.ipynb`**: cleans and joins the data, keeps only reviews
   from before the release, and splits the films into train, validation and test.
2. **`phase2_feature_engineering.ipynb`**: turns the film details and review text into
   numbers a model can use.
3. **`phase3_modelling.ipynb`**: builds the models (a critic-score baseline, random forests
   and a neural network), tests them, explains them (SHAP, partial dependence,
   counterfactuals) and puts a value on them.

The files starting with `1_`, `2_` and `3_` are older versions. Use the `phase` notebooks.

## Main results

- The critic score alone is only a little better than guessing (test ROC AUC 0.565).
- Adding film details helps a lot. The best model, a neural network, reaches a test ROC AUC
  of 0.697.
- The review text adds little on top of the critic score.
- If a distributor funded the top 25% of films picked by the model, it would back 34 flops
  instead of 52 when picking by Metascore.

## The data

The three source files are not on GitHub. Put them in the main folder before running:

- `metaClean43Brightspace.xlsx`: film details and Metacritic scores
- `ExpertReviews.xlsx`: critic reviews
- `sales.xlsx`: budgets and box office

The notebooks create the other files themselves (CSV tables and the `features/` folder).

## How to run

Install the packages:

```bash
pip install jupyterlab numpy pandas matplotlib scikit-learn openpyxl sentence-transformers torch keras joblib shap bertopic
```

Then open the notebooks in Jupyter and run them in order. Phase 2 downloads a small text
model the first time. Phase 3 takes about 15 minutes.

## Who did what

Everybody contributed to every part of the report. As a team we cleaned the data, chose the
features and wrote the conclusion together.

- **Viktor Shaurek:** neural network (section 5), testing on the test films (section 6) and
  honesty checks (section 10). Code for model selection (section 7), business value
  (section 8) and the conclusion (section 13).
- **Fred Oboh:** random forests (section 4) and counterfactuals (section 12). Code for
  feature engineering, SHAP (section 11) and review themes with BERTopic (section 14).
- **Daniil Malygin:** baseline logistic regression (section 3), feature importance plots
  for the random forests (section 4), partial dependence plots (section 11.3), some feature
  engineering and the conclusion (section 13).
- **Huyen Nguyen:** most of the data cleaning (phase 1), feature engineering (phase 2),
  saving the model and the what-if translator (section 9), SHAP (section 11) and BERTopic
  (section 14).

Section numbers refer to `phase3_modelling.ipynb`.

