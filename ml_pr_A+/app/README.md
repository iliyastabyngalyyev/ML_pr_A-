# Term Deposit Predictor (Team 38)

A Streamlit app that predicts, **before a call is made**, whether a bank client is likely to
open a term deposit. It uses our best model from the project: an SVM (RBF kernel,
class-weighted) trained on the UCI Bank Marketing dataset (bank-full.csv).
Test F1 for "yes" is 0.456, against 0.276 for the baseline logistic regression.

## Files

| File | What it does |
|---|---|
| `app.py` | The web app: title, inputs, **Predict** button, prediction |
| `preprocess.py` | The Week 2/3 preprocessing (the same 41 features as the notebook) |
| `train_model.py` | Run once on your laptop to create `model.joblib` |
| `model.joblib` | The saved model. The app only loads it and never retrains |
| `requirements.txt` | Libraries for Streamlit Community Cloud |

## 1. The model is already trained

`model.joblib` is already in this folder. It was trained with `train_model.py` on
bank-full.csv using **Python 3.13, scikit-learn 1.9.1 and numpy 2.5.3**, and it reproduces
the notebook exactly:

- accuracy 0.826, precision 0.359, recall 0.624, F1 0.456
- confusion matrix: TN 6,806 · FP 1,179 · FN 398 · TP 660

`requirements.txt` pins these versions, so the cloud loads the model correctly.
Only re-run `python train_model.py` (with bank-full.csv in the folder) if you change the
model. If you do, put the scikit-learn and numpy versions it uses into `requirements.txt`.

## 2. Run it locally (this is also your backup on exam day)

```
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## 3. Deploy on Streamlit Community Cloud

1. Create a **public** GitHub repository (for example `team38-term-deposit-app`).
2. Upload `app.py`, `preprocess.py`, `model.joblib`, `requirements.txt` and `README.md`.
   You do **not** need to upload `bank-full.csv` or `train_model.py`, but you can.
3. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, and choose
   the repository, branch `main` and file `app.py`.
4. Under **Advanced settings**, choose **Python 3.13** (the version the model was trained
   with). If 3.13 is not offered, choose the closest one.
5. Click **Deploy**. Wait for it to finish, open the link on your phone, and submit the link.

If the cloud log shows an error about versions, make sure the `scikit-learn==` version in
`requirements.txt` is the same one `train_model.py` printed.
