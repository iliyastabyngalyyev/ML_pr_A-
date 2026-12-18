"""Team 38 preprocessing, shared by train_model.py and app.py.

These are exactly the Week 2 / Week 3 steps from Team_38_Week3_Modelling.ipynb (In[27]),
so the app turns raw inputs into the same 41 features the SVM was trained on.
"""
import numpy as np
import pandas as pd

JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]
MARITAL = ["divorced", "married", "single"]
EDUCATION = ["primary", "secondary", "tertiary", "unknown"]
CONTACT = ["cellular", "telephone", "unknown"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
POUTCOME = ["failure", "other", "success", "unknown"]
YES_NO = ["no", "yes"]

SCALE_COLS = ["age", "day", "education", "pdays", "balance_log", "campaign_log", "previous_log"]
ONEHOT_COLS = ["job", "marital", "contact", "month", "poutcome"]


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw bank-full.csv columns (without y) -> encoded features, as in the notebook."""
    data = raw.copy()

    # Missing values (Week 2, Section 3)
    data["education_unknown"] = (data["education"] == "unknown").astype(int)
    data["education"] = data["education"].replace("unknown", "secondary")
    data["poutcome"] = data["poutcome"].replace("unknown", "no_previous_campaign")

    # Feature engineering (Week 2, Section 4)
    data["was_contacted_before"] = (data["pdays"] != -1).astype(int)
    data.loc[data["pdays"] == -1, "pdays"] = 0
    data["balance_log"] = np.sign(data["balance"]) * np.log1p(data["balance"].abs())
    data["campaign_log"] = np.log1p(data["campaign"])
    data["previous_log"] = np.log1p(data["previous"])
    data = data.drop(columns=["balance", "campaign", "previous", "duration"], errors="ignore")

    # Encoding (Week 2, Section 4.4)
    for c in ["default", "housing", "loan"]:
        data[c] = (data[c] == "yes").astype(int)
    data["education"] = data["education"].map({"primary": 0, "secondary": 1, "tertiary": 2})
    # Fix the list of categories (sorted, as pandas does on the full data), so that one
    # client typed into the app gets the same dummy columns as the training data and
    # drop_first drops the same level (admin., divorced, cellular, apr, failure).
    categories = {
        "job": JOBS, "marital": MARITAL, "contact": CONTACT, "month": MONTHS,
        "poutcome": ["failure", "no_previous_campaign", "other", "success"],
    }
    for col, cats in categories.items():
        data[col] = pd.Categorical(data[col], categories=sorted(cats))
    data = pd.get_dummies(data, columns=ONEHOT_COLS, drop_first=True, dtype=int)
    return data


def features_for_model(raw: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Encode raw rows and put the columns in the exact order the model was trained with.

    One client only produces the dummy columns of its own categories, so the other dummy
    columns are added as 0.
    """
    return build_features(raw).reindex(columns=columns, fill_value=0)
