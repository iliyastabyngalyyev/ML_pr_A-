import random
import sys
from pathlib import Path
from urllib.parse import quote

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent  # the folder that holds app.py, preprocess.py and model.joblib
sys.path.insert(0, str(HERE))

from preprocess import (CONTACT, EDUCATION, JOBS, MARITAL, MONTHS, YES_NO,
                        features_for_model)

st.set_page_config(page_title="Term Deposit Predictor - Team 38", page_icon="📞",
                   layout="centered")


@st.cache_resource
def load_model():
    # The model is trained once in train_model.py and only loaded here (never retrained).
    return joblib.load(HERE / "model.joblib")


bundle = load_model()
model, columns = bundle["model"], bundle["columns"]


def html(markup):
    # Strip indentation so Markdown never turns the HTML into a code block.
    st.markdown("\n".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Background: falling snow and small elves holding telephones (drawn as SVG)
# --------------------------------------------------------------------------------------
ELF_SVG = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 74'>
  <ellipse cx='26' cy='70.5' rx='4.6' ry='2.6' fill='#2f9d57'/>
  <ellipse cx='38' cy='70.5' rx='4.6' ry='2.6' fill='#2f9d57'/>
  <path d='M21 68 Q21 52 32 51 Q43 52 43 68 Z' fill='#e8474f'/>
  <path d='M24 53 Q28 57 32 53 Q36 57 40 53 Q36 50 32 50 Q28 50 24 53 Z' fill='#ffffff'/>
  <circle cx='32' cy='60' r='1.4' fill='#f5c542'/>
  <circle cx='32' cy='64.5' r='1.4' fill='#f5c542'/>
  <path d='M22 57 Q17 61 19 65' stroke='#e8474f' stroke-width='4.2' fill='none' stroke-linecap='round'/>
  <circle cx='19.3' cy='65.5' r='2.4' fill='#ffd9b8'/>
  <path d='M17.5 37 Q8 35 5 28 Q12 30 18 33 Z' fill='#ffcaa3'/>
  <path d='M46.5 37 Q56 35 59 28 Q52 30 46 33 Z' fill='#ffcaa3'/>
  <circle cx='32' cy='38' r='15' fill='#ffd9b8'/>
  <ellipse cx='26' cy='39' rx='2.7' ry='3.4' fill='#2d2a32'/>
  <ellipse cx='38' cy='39' rx='2.7' ry='3.4' fill='#2d2a32'/>
  <circle cx='27' cy='37.6' r='1.1' fill='#ffffff'/>
  <circle cx='39' cy='37.6' r='1.1' fill='#ffffff'/>
  <ellipse cx='21.5' cy='44' rx='3' ry='1.9' fill='#ff9aa8' opacity='0.75'/>
  <ellipse cx='42.5' cy='44' rx='3' ry='1.9' fill='#ff9aa8' opacity='0.75'/>
  <path d='M29 45 Q32 48 35 45' stroke='#9b4a3c' stroke-width='1.4' fill='none' stroke-linecap='round'/>
  <path d='M15 28 Q17 8 36 7 Q50 7 55 19 Q48 15 42 16 Q49 21 50 28 Z' fill='#2f9d57'/>
  <circle cx='55' cy='19.5' r='4.2' fill='#ffffff'/>
  <rect x='13.5' y='25' width='37' height='6.5' rx='3.2' fill='#ffffff'/>
  <g transform='rotate(14 50 40)'>
    <rect x='45.5' y='31' width='9' height='16' rx='2.2' fill='#26262e'/>
    <rect x='46.9' y='33' width='6.2' height='10' rx='1' fill='#9fd0ff'/>
  </g>
  <path d='M42 58 Q50 56 49 47' stroke='#e8474f' stroke-width='4.2' fill='none' stroke-linecap='round'/>
  <circle cx='48.6' cy='46' r='2.6' fill='#ffd9b8'/>
</svg>
"""
ELF_URI = "data:image/svg+xml;utf8," + quote(" ".join(ELF_SVG.split()))

rng = random.Random(38)
flakes = "".join(
    f'<div class="flake" style="left:{rng.uniform(0, 100):.1f}%;'
    f'width:{s:.1f}px;height:{s:.1f}px;opacity:{rng.uniform(.45, .95):.2f};'
    f'animation-duration:{rng.uniform(9, 20):.1f}s;'
    f'animation-delay:-{rng.uniform(0, 20):.1f}s;"></div>'
    for s in (rng.uniform(2, 6) for _ in range(70)))
elves = "".join(
    f'<div class="elf" style="left:{x:.1f}%;width:{w}px;height:{w * 74 / 64:.0f}px;'
    f'animation-duration:{rng.uniform(20, 30):.1f}s;'
    f'animation-delay:-{rng.uniform(0, 30):.1f}s;"></div>'
    for x, w in [(5, 44), (21, 36), (40, 40), (62, 38), (78, 46), (92, 36)])

# --------------------------------------------------------------------------------------
# Styling. Light or dark follows the theme chosen in Streamlit's menu (the three dots
# in the top-right corner: System / Light / Dark).
# --------------------------------------------------------------------------------------
theme = getattr(st.context, "theme", None)
mode = getattr(theme, "type", None) or "dark"
if mode == "light":
    P = dict(bg1="#f4f7fd", bg2="#e8eef9", bg3="#dce6f6", text="#13254d", muted="#55658a",
             line="#cfd9ec", card="rgba(255, 255, 255, 0.96)", input="#ffffff",
             input_line="#c4d0e6", hover="#eef3fb", side="#ffffff", flake="#9db3d9")
else:
    P = dict(bg1="#0a1530", bg2="#0f2148", bg3="#142a58", text="#e9eef8", muted="#a9b6d3",
             line="#22345f", card="rgba(10, 21, 48, 0.96)", input="#13244a",
             input_line="#2a3f6e", hover="#1d3263", side="#0b1736", flake="#ffffff")

CSS = """
<style>
[data-testid="stHeader"] { background: transparent; }
footer { display: none !important; }

/* isolation keeps the snow layer between the page background and the content */
.stApp { background: linear-gradient(180deg, BG1 0%, BG2 60%, BG3 100%); color: TEXT;
  isolation: isolate; }

.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p { color: TEXT; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  color: MUTED !important; }

/* Sidebar (open and close it with the arrow in the top-left corner) */
[data-testid="stSidebar"] { background: SIDE; border-right: 1px solid LINE; }
[data-testid="stSidebar"] * { color: TEXT; }
.about p { margin: 0 0 12px; line-height: 1.5; }
.about .team { color: MUTED !important; font-size: 13px; margin-top: 18px; }

/* Snow and elves: behind all text and inputs */
.sky { position: fixed; inset: 0; overflow: hidden; pointer-events: none; z-index: -1; }
.flake { position: absolute; top: -12px; border-radius: 50%; background: FLAKE;
  animation-name: fall; animation-timing-function: linear;
  animation-iteration-count: infinite; }
.elf { position: absolute; top: -90px; background-image: url("ELF_URI");
  background-size: contain; background-repeat: no-repeat; opacity: .95;
  animation-name: drift; animation-timing-function: linear;
  animation-iteration-count: infinite; }
@keyframes fall { from { transform: translate(0, 0); }
  to { transform: translate(40px, 108vh); } }
@keyframes drift {
  0%   { transform: translate(0, 0) rotate(-8deg); }
  25%  { transform: translate(30px, 28vh) rotate(8deg); }
  50%  { transform: translate(-10px, 56vh) rotate(-8deg); }
  75%  { transform: translate(25px, 84vh) rotate(8deg); }
  100% { transform: translate(0, 115vh) rotate(-8deg); } }

/* Header */
.header { margin: 6px 0 22px; }
.header .kicker { color: #d9a520 !important; font-size: 13px; font-weight: 600;
  letter-spacing: .08em; text-transform: uppercase; margin: 0 0 6px; }
.header h1 { color: TEXT !important; font-size: 34px; line-height: 1.15; margin: 0 0 10px;
  padding: 0; }
.header p { color: MUTED !important; margin: 0; font-size: 16px; line-height: 1.5; }

/* Form */
[data-testid="stForm"] { background: CARD; border: 1px solid LINE !important;
  border-radius: 12px; padding: 20px 22px; }
.section { font-size: 18px; font-weight: 600; color: TEXT; margin: 8px 0 6px;
  padding-bottom: 6px; border-bottom: 1px solid LINE; }

/* Inputs */
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] > div, [data-baseweb="input"] {
  background: INPUT !important; color: TEXT !important; border-color: INBORDER !important; }
[data-baseweb="select"] * { color: TEXT !important; }
[data-testid="stNumberInput"] button { background: INPUT !important; color: TEXT !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] {
  background: INPUT !important; color: TEXT !important; }
[data-baseweb="popover"] li:hover { background: HOVER !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] { color: MUTED !important; }

/* Predict button */
[data-testid="stFormSubmitButton"] button { background: #f0c24b !important;
  border: none !important; border-radius: 8px !important; padding: 10px 0 !important; }
[data-testid="stFormSubmitButton"] button p { color: #0a1530 !important; font-weight: 700;
  font-size: 16px; }
[data-testid="stFormSubmitButton"] button:hover { background: #f5d06c !important; }

/* Result */
.result { border-radius: 12px; padding: 18px 22px; margin-top: 18px; }
.result.yes { background: #1f7a4a; }
.result.no { background: #a3333b; }
.result h2 { color: #ffffff !important; margin: 0 0 4px; font-size: 24px; padding: 0; }
.result p { color: #f2f5fb !important; margin: 0; }
.meter { background: CARD; border: 1px solid LINE; border-radius: 12px;
  padding: 14px 18px; margin-top: 12px; }
.meter .row { display: flex; justify-content: space-between; font-size: 13px; color: MUTED; }
.meter .row span { color: MUTED !important; }
.meter .bar { position: relative; height: 8px; border-radius: 4px; margin: 10px 0 8px;
  background: linear-gradient(90deg, #a3333b, #8a93a6 50%, #1f7a4a); }
.meter .zero { position: absolute; left: 50%; top: -4px; width: 2px; height: 16px;
  background: TEXT; opacity: .6; }
.meter .needle { position: absolute; top: -5px; width: 18px; height: 18px; border-radius: 50%;
  background: #ffffff; border: 3px solid #13254d; transform: translateX(-50%); }
.meter b { color: TEXT !important; }
.note { margin-top: 12px; padding: 12px 16px; border-radius: 8px; font-size: 14px;
  background: CARD; border-left: 3px solid #f0c24b; color: TEXT; }
</style>
"""
for key, value in {"BG1": P["bg1"], "BG2": P["bg2"], "BG3": P["bg3"], "TEXT": P["text"],
                   "MUTED": P["muted"], "LINE": P["line"], "CARD": P["card"],
                   "INPUT": P["input"], "INBORDER": P["input_line"], "HOVER": P["hover"],
                   "SIDE": P["side"], "FLAKE": P["flake"], "ELF_URI": ELF_URI}.items():
    CSS = CSS.replace(key, value)

st.markdown(CSS, unsafe_allow_html=True)
html(f'<div class="sky">{flakes}{elves}</div>')

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.header("About the model")
    html("""
<div class="about">
<p><b>Model:</b> Support Vector Machine (RBF kernel, class-weighted)</p>
<p><b>Data:</b> UCI Bank Marketing, 45,211 calls of a Portuguese bank (80% used for training)</p>
<p><b>Test F1 (yes):</b> 0.456, baseline logistic regression 0.276</p>
<p><b>Recall:</b> finds 62 of every 100 real subscribers</p>
<p><b>Precision:</b> 36% of its 'yes' answers are right, so about 2.8 calls per new customer
instead of 8.5 at random</p>
<p>Call duration is <b>not</b> used: it is only known after the call.</p>
<p class="team">Team 38: Askarbekkyzy Akzhainak, Tabyngalyyev Ylyas, Kulibay Mirzaakhmet</p>
</div>
""")

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
html("""
<div class="header">
<p class="kicker">Bank call-centre assistant</p>
<h1>Will this client open a term deposit?</h1>
<p>Enter the details of a bank client and the planned call. The app predicts, before the
call is made, whether the client is likely to subscribe to a term deposit, so the call
centre can decide whom to call first.</p>
</div>
""")


def section(text):
    html(f'<div class="section">{text}</div>')


# --------------------------------------------------------------------------------------
# Form (starts with demo Example 1: a first-time client called in May -> NO)
# --------------------------------------------------------------------------------------
with st.form("client"):
    section("Client")
    c1, c2 = st.columns(2)
    age = c1.slider("Age", 18, 95, 35)
    job = c2.selectbox("Job", JOBS, index=JOBS.index("blue-collar"))
    marital = c1.selectbox("Marital status", MARITAL, index=MARITAL.index("married"))
    education = c2.selectbox("Education", EDUCATION, index=EDUCATION.index("primary"))
    balance = c1.number_input("Average yearly balance (euros)", min_value=-10000,
                              max_value=120000, value=200, step=100)
    default = c2.selectbox("Has credit in default?", YES_NO)
    housing = c1.selectbox("Has a housing loan?", YES_NO, index=1)
    loan = c2.selectbox("Has a personal loan?", YES_NO, index=1)

    section("This campaign")
    c3, c4 = st.columns(2)
    contact = c3.selectbox("Contact type", CONTACT, index=CONTACT.index("unknown"))
    month = c4.selectbox("Month of the call", MONTHS, index=MONTHS.index("may"))
    day = c3.slider("Day of the month", 1, 31, 20)
    campaign = c4.number_input("Number of calls in this campaign (including this one)",
                               min_value=1, max_value=63, value=5)

    section("Previous campaign")
    contacted_before = st.checkbox("The client was contacted in an earlier campaign")
    c5, c6, c7 = st.columns(3)
    poutcome_prev = c5.selectbox("Outcome of that campaign", ["success", "failure", "other"])
    pdays_prev = c6.number_input("Days since that contact", min_value=1, max_value=871,
                                 value=90)
    previous_prev = c7.number_input("Number of earlier contacts", min_value=1, max_value=275,
                                    value=1)
    st.caption("The three fields above are used only if the box is ticked. Otherwise the "
               "client counts as never contacted before (as in the data: pdays = -1, "
               "poutcome = unknown).")

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

# --------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------
if submitted:
    if contacted_before:
        pdays, previous, poutcome = pdays_prev, previous_prev, poutcome_prev
    else:
        pdays, previous, poutcome = -1, 0, "unknown"

    raw = pd.DataFrame([dict(age=age, job=job, marital=marital, education=education,
                             default=default, balance=balance, housing=housing, loan=loan,
                             contact=contact, day=day, month=month, campaign=campaign,
                             pdays=pdays, previous=previous, poutcome=poutcome)])
    X = features_for_model(raw, columns)
    pred = int(model.predict(X)[0])
    score = float(model.decision_function(X)[0])

    if pred == 1:
        cls, title = "yes", "Prediction: YES"
        sub = "Likely to open a term deposit. Put this client near the top of the call list."
    else:
        cls, title = "no", "Prediction: NO"
        sub = "Unlikely to open a term deposit. Call clients with a 'yes' prediction first."
    pos = 50 + max(-2.0, min(2.0, score)) / 2.0 * 46  # score -2..+2 -> 4%..96% of the bar
    html(f"""
<div class="result {cls}"><h2>{title}</h2><p>{sub}</p></div>
<div class="meter">
<div class="row"><span>less likely</span><span>SVM score: <b>{score:+.2f}</b></span>
<span>more likely</span></div>
<div class="bar"><div class="zero"></div><div class="needle" style="left:{pos:.1f}%"></div></div>
<div class="row"><span>Above 0 means 'yes', below 0 means 'no'. The further from 0, the surer
the model.</span></div>
</div>
""")
    if not contacted_before:
        html('<div class="note">This is a first-time contact. Our error analysis showed the '
             'model finds only about half of first-time subscribers, so "no" is less certain '
             'here.</div>')
