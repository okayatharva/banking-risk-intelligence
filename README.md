# Banking Risk Intelligence

Portfolio prototype that estimates credit default risk and summarises a loan portfolio. Not a lending or regulatory system.

## Run
    bash run.sh          # macOS/Linux, sets up everything
    python -m pytest     # tests (with .venv active)

Windows: `python -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`, `streamlit run app.py`.

## Data
[UCI South German Credit](https://archive.ics.uci.edu/dataset/573/south+german+credit): 1,000 loans from 1973-75, amounts in DM. Downloaded on first run. If that fails, clearly labelled synthetic data is used. Your earlier notebooks are in `src/`.

## Method
- Logistic regression, decision tree, random forest, gradient boosting.
- Stratified 80/20 split; model chosen by 5-fold CV ROC-AUC on training data; preprocessing fitted inside each fold.
- Portfolio scores are out-of-fold.
- Personal status/sex and foreign-worker fields are excluded from the model and shown only as a group check.
- Explanations show the PD change when an input is replaced by its typical value (not SHAP, not causal).
- Expected loss = PD x LGD x EAD. LGD is an assumption; EAD is the original loan amount.

## Deploy
Push to GitHub, then in Streamlit Community Cloud choose the repo and `app.py`. No secrets needed.

## Limitations
Small, old sample with bad loans oversampled, so PDs are not real-world default rates. No income, outstanding balance, geography or dates. No drift monitoring or hyperparameter search.
