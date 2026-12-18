# Team 38 – Live Demo Script (3 minutes + questions)

**Before the demo:** open the app link **15–30 minutes before** (free apps go to sleep).
Keep a laptop ready with `streamlit run app.py` as a backup.

## 0:00–0:30 · The problem: Akzhainak
> "Good afternoon, we are Team 38. A Portuguese bank sells term deposits by phone, but only
> about one client in nine says yes, so most calls are wasted. Our app predicts, before the
> call, whether a client will open a deposit, so the call centre can call the likely
> clients first. We trained it on the UCI Bank Marketing data: 45,211 real calls."

## 0:30–1:00 · The model: Ylyas
> "Our best model is a Support Vector Machine with an RBF kernel and class weights. Only
> 11.7% of clients say yes, so we judge it by F1, not accuracy. It reaches F1 0.456,
> against 0.276 for our logistic regression baseline: it finds 62 of every 100 real
> subscribers. The app loads the saved model and does not retrain it. We did not use
> call duration, because it is only known after the call."

## 1:00–2:00 · Live demo: Mirzaakhmet (types in the app)

The app opens with Example 1 already filled in, so the first prediction is instant and
the time goes on explaining.

**Example 1: a first-time client → NO** (the values the app starts with; just point at them)

| Field | Value |
|---|---|
| Age · Job · Marital · Education | 35 · blue-collar · married · primary |
| Balance · Default · Housing loan · Personal loan | 200 · no · yes · yes |
| Contact type · Month · Day | unknown · may · 20 |
| Calls in this campaign | 5 |
| Contacted in an earlier campaign | ☐ not ticked |

*Click **Predict** → **NO** (SVM score −1.06).*

> "First, a 35-year-old blue-collar client who was never contacted before, called in May,
> already called five times. Prediction: NO. That matches our data: May has only 6.7% yes,
> and more calls in one campaign mean less interest."

**Example 2: the same client, different situation → YES** (change only 4 things)

1. **Tick** "The client was contacted in an earlier campaign" and leave the outcome as
   **success** (90 days, 1 contact).
2. Month: **oct**.
3. Contact type: **cellular**.
4. Calls in this campaign: **1**.

*Click **Predict** → **YES** (SVM score +1.53).*

> "Now the same person, but their previous campaign was a success, we call them in October
> on their mobile, for the first time this campaign. Prediction: YES. A previous success is
> the strongest signal in our data: 64.7% of those clients subscribe."

*(Checked with the real trained model. Ticking "success" alone already flips the answer
to YES, score +0.39. Use this if the examiner asks which input matters most.)*

## 2:00–3:00 · Wrap-up: Ylyas (strength) and Akzhainak (limitation)
> **Ylyas:** "What the model does well: it finds clients with a successful previous campaign
> and good months, and needs about 2.8 calls per new customer instead of 8.5 when calling
> at random."
>
> **Akzhainak:** "The limitation: it is weak on first-time contacts. It finds only about
> half of those subscribers, because with no history they look like thousands of clients
> who said no. More data about new clients would help most."

## Likely questions

| Question | Answer |
|---|---|
| How does the app work? | "app.py loads model.joblib once. When you press Predict, preprocess.py turns the inputs into the same 41 features as in training, and the saved SVM predicts." |
| Why is there no "call duration" input? | "It is only known after the call, so using it would be data leakage." |
| What is the SVM score? | "The distance from the SVM's boundary. Above 0 means yes, below 0 means no, and the further from 0, the more sure the model is." |
| Why does the model need scaling? | "The SVM works with distances, so the 7 numeric columns are standardised. The scaler is inside the saved Pipeline, fitted on the training data only." |
| What if a field is "unknown"? | "We kept 'unknown' as its own category, as in training. 'Never contacted before' is the same as pdays = −1 in the original data." |
| How good is it? | "Test F1 0.456, recall 0.624, precision 0.359, accuracy 0.826, and CV F1 0.437 ± 0.011." |
| Why not accuracy? | "Always saying 'no' already gives 88.3% accuracy but finds nobody." |
