import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score


st.set_page_config(page_title="Human Activity Recognition System", layout="wide")

# ---------- Global font + theme polish ----------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"], .stMarkdown, .kpi-card, .kpi-card * {
        font-family: 'Poppins', sans-serif !important;
    }
    .block-container {
        max-width: 1220px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Poppins', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }
    .section-label {
        text-transform: uppercase;
        font-size: 0.72rem;
        letter-spacing: 0.18em;
        color: #B87A7A;
        font-weight: 500;
        margin-bottom: 0.75rem;
        display: block;
    }

    /* Hero CTA button */
    .demo-btn {
        display: inline-block;
        background-color: #C58B8B;
        color: #0A0A0A !important;
        text-decoration: none !important;
        padding: 12px 28px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.75rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-top: 10px;
        transition: background 0.2s ease;
    }
    .demo-btn:hover {
        background-color: #D49E9E;
        color: #0A0A0A !important;
    }

    /* KPI Cards */
    .kpi-card {
        background-color: #141414;
        border: 1px solid #242424;
        border-radius: 10px;
        padding: 22px 24px;
        margin-bottom: 12px;
    }
    .kpi-card.best {
        border: 1.5px solid #B87A7A;
        background-color: #161313;
    }
    .kpi-tag {
        color: #B87A7A;
        font-size: 0.65rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 14px;
    }
    .kpi-name {
        color: #D8D8D8;
        font-size: 0.92rem;
        font-weight: 400;
        margin-bottom: 6px;
    }
    .kpi-val {
        color: #FFFFFF;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }

    /* Streamlit widgets */
    .stButton > button {
        background-color: #B87A7A !important;
        color: #0A0A0A !important;
        border: none !important;
        border-radius: 5px !important;
        padding: 0.6rem 1.6rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
        font-size: 0.75rem !important;
    }
    .stButton > button:hover {
        background-color: #C98F8F !important;
        color: #0A0A0A !important;
    }
    div[data-testid="stAlert"] {
        background-color: #161616 !important;
        border-left: 3px solid #B87A7A !important;
        color: #F5F5F5 !important;
    }
    div[data-testid="stDataFrame"] {
        background-color: #161616 !important;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Load artifacts ----------
model = joblib.load("model.pkl")
models = {
    "Logistic Regression": model,
    "KNN": joblib.load("knn.pkl"),
    "Decision Tree": joblib.load("dt.pkl"),
    "Naive Bayes": joblib.load("gnb.pkl"),
}
scaler = joblib.load("scaler.pkl")
results = pd.read_csv("results.csv")
samples = pd.read_csv("demo_samples.csv")

def get_features(df):
    return df.drop(columns=["subject", "Activity"], errors="ignore")

HERO_SVG = """<svg width="540" height="260" viewBox="0 0 540 260" fill="none"
             xmlns="http://www.w3.org/2000/svg">
            <!-- Ground line -->
            <line x1="18" y1="204" x2="522" y2="204" stroke="#4A3A3A" stroke-width="1.2"/>

            <!-- 1. STANDING -->
            <g stroke="#C58B8B" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" fill="none">
                <circle cx="68" cy="48" r="14" fill="#C58B8B" stroke="none"/>
                <line x1="68" y1="62" x2="68" y2="126"/>
                <line x1="68" y1="76" x2="48" y2="112"/>
                <line x1="68" y1="76" x2="88" y2="112"/>
                <line x1="68" y1="126" x2="56" y2="198"/>
                <line x1="68" y1="126" x2="80" y2="198"/>
            </g>
            <text x="68" y="236" fill="#D0D0D0" font-size="11.5" font-family="Poppins, sans-serif"
                  letter-spacing="0.12em" text-anchor="middle">STANDING</text>

            <!-- 2. WALKING -->
            <g stroke="#C58B8B" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" fill="none">
                <circle cx="196" cy="48" r="14" fill="#C58B8B" stroke="none"/>
                <line x1="196" y1="62" x2="192" y2="126"/>
                <line x1="195" y1="76" x2="174" y2="96"/>
                <line x1="174" y1="96" x2="164" y2="88"/>
                <line x1="195" y1="76" x2="218" y2="108"/>
                <line x1="192" y1="126" x2="164" y2="160"/>
                <line x1="164" y1="160" x2="158" y2="198"/>
                <line x1="192" y1="126" x2="222" y2="166"/>
                <line x1="222" y1="166" x2="232" y2="198"/>
            </g>
            <text x="196" y="236" fill="#D0D0D0" font-size="11.5" font-family="Poppins, sans-serif"
                  letter-spacing="0.12em" text-anchor="middle">WALKING</text>

            <!-- 3. SITTING -->
            <g stroke="#C58B8B" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" fill="none">
                <circle cx="326" cy="68" r="14" fill="#C58B8B" stroke="none"/>
                <line x1="326" y1="82" x2="326" y2="142"/>
                <line x1="326" y1="96" x2="350" y2="132"/>
                <line x1="326" y1="142" x2="362" y2="142"/>
                <line x1="362" y1="142" x2="362" y2="198"/>
                <line x1="306" y1="142" x2="362" y2="142" stroke="#9A6C6C" stroke-width="3"/>
                <line x1="312" y1="142" x2="312" y2="198" stroke="#9A6C6C" stroke-width="3"/>
                <line x1="358" y1="142" x2="358" y2="198" stroke="#9A6C6C" stroke-width="3"/>
            </g>
            <text x="330" y="236" fill="#D0D0D0" font-size="11.5" font-family="Poppins, sans-serif"
                  letter-spacing="0.12em" text-anchor="middle">SITTING</text>

            <!-- 4. LAYING -->
            <g stroke="#C58B8B" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" fill="none">
                <circle cx="446" cy="172" r="14" fill="#C58B8B" stroke="none"/>
                <line x1="460" y1="180" x2="516" y2="180"/>
                <line x1="478" y1="180" x2="488" y2="156"/>
                <line x1="452" y1="192" x2="496" y2="196"/>
            </g>
            <text x="472" y="236" fill="#D0D0D0" font-size="11.5" font-family="Poppins, sans-serif"
                  letter-spacing="0.12em" text-anchor="middle">LAYING</text>
        </svg>"""

# ---------- HERO SECTION ----------
hero_left, hero_right = st.columns([1.05, 1.15], vertical_alignment="center")

with hero_left:
    st.html("""
    <div style="padding: 20px 0 10px 0;">
        <p style="color:#B87A7A; letter-spacing:0.18em; font-size:0.72rem;
                  text-transform:uppercase; margin-bottom:16px; font-weight:500;">
            SMARTPHONE SENSORS / MACHINE LEARNING
        </p>
        <h1 style="color:#FFFFFF; font-size:3.2rem; line-height:1.08; margin:0; font-weight:700;">
            Human Activity<br>Recognition
        </h1>
        <p style="color:#B0B0B0; max-width:480px; margin-top:22px; font-size:1rem; line-height:1.65;">
            Predict whether a person is walking, standing,
            sitting or laying down, using the motion sensors of
            a smartphone.
        </p>
        <a href="#demo" class="demo-btn">TRY THE DEMO</a>
    </div>
    """)

with hero_right:
    st.image(HERO_SVG, width="stretch")

st.markdown('<div style="border-bottom:1px solid #222; margin: 1.5rem 0;"></div>', unsafe_allow_html=True)

# ---------- MODEL RESULTS (KPI CARDS) ----------
st.markdown('<span class="section-label">MODEL RESULTS</span>', unsafe_allow_html=True)

best_idx = results["Accuracy"].idxmax()
cols = st.columns(len(results))

for col, (idx, row) in zip(cols, results.iterrows()):
    is_best = (idx == best_idx)
    card_class = "kpi-card best" if is_best else "kpi-card"
    tag_html = '<div class="kpi-tag">BEST MODEL</div>' if is_best else ""
    acc_pct = f"{row['Accuracy'] * 100:.2f}%"
    with col:
        st.html(f"""
        <div class="{card_class}">
            {tag_html}
            <div class="kpi-name">{row['Model']}</div>
            <div class="kpi-val">{acc_pct}</div>
        </div>
        """)

# Bar chart for model comparison
st.bar_chart(results, x="Model", y="Accuracy", color="#C58B8B", height=260)

# ---------- TRY A SAMPLE (demo anchor target) ----------
st.markdown('<div id="demo" style="padding-top: 1.5rem;"></div>', unsafe_allow_html=True)
st.markdown('<span class="section-label">TRY A SAMPLE</span>', unsafe_allow_html=True)

choice = st.selectbox(
    "Choose a sample",
    range(len(samples)),
    format_func=lambda i: "Sample " + str(i + 1),
)
if st.button("Predict sample"):
    row = get_features(samples.loc[[choice]])
    pred = model.predict(scaler.transform(row))[0]
    st.success("Predicted activity: " + pred)
    st.write("Actual activity: " + samples.loc[choice, "Activity"])

# ---------- UPLOAD ----------
st.markdown('<span class="section-label" style="margin-top: 1.5rem;">UPLOAD YOUR OWN FILE</span>',
            unsafe_allow_html=True)

file = st.file_uploader("Upload a CSV file", type="csv")
if file is not None:
    data = pd.read_csv(file)
    X = scaler.transform(get_features(data))
    data["Predicted"] = model.predict(X)
    if "Activity" in data.columns:
        st.dataframe(data[["Activity", "Predicted"]])
        file_results = pd.DataFrame({
            "Model": list(models.keys()),
            "Accuracy": [
                round(accuracy_score(data["Activity"], m.predict(X)), 4)
                for m in models.values()
            ],
        })
        st.subheader("Accuracy on the uploaded file")
        st.dataframe(file_results, hide_index=True)
        st.bar_chart(file_results, x="Model", y="Accuracy", color="#C58B8B")
    else:
        st.dataframe(data[["Predicted"]])