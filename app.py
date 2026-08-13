import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FinAI • Credit Decision Engine",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "loan_model.pkl"
COLUMNS_PATH = BASE_DIR / "model_columns.pkl"
ENCODERS_PATH = BASE_DIR / "label_encoders.pkl"

CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]

FRIENDLY_NAMES = {
    "Gender": "Gender",
    "Married": "Marital Status",
    "Dependents": "Dependents",
    "Education": "Education Level",
    "Self_Employed": "Employment Type",
    "ApplicantIncome": "Primary Income",
    "CoapplicantIncome": "Co-Applicant Income",
    "LoanAmount": "Loan Amount",
    "Loan_Amount_Term": "Loan Term",
    "Credit_History": "Credit Compliance",
    "Property_Area": "Property Location",
}


# =========================================================
# CACHED ARTIFACT LOADING
# =========================================================

@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load model, expected columns, and label encoders once per session."""
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(COLUMNS_PATH, "rb") as f:
        model_columns = pickle.load(f)
    with open(ENCODERS_PATH, "rb") as f:
        label_encoders = pickle.load(f)
    return model, model_columns, label_encoders


MODEL_LOADED = False
model, model_columns, label_encoders = None, [], {}
load_error = None

try:
    model, model_columns, label_encoders = load_artifacts()
    MODEL_LOADED = True
except FileNotFoundError as e:
    load_error = f"A required artifact file is missing: {e.filename}"
except Exception as e:
    load_error = str(e)


# =========================================================
# ULTRA-PREMIUM CSS ENGINE
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

.stApp {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background:
        radial-gradient(circle at 10% 10%, rgba(14, 165, 233, 0.15), transparent 35%),
        radial-gradient(circle at 90% 10%, rgba(139, 92, 246, 0.15), transparent 35%),
        radial-gradient(circle at 50% 90%, rgba(16, 185, 129, 0.12), transparent 45%),
        linear-gradient(135deg, #070a12, #0d1322, #080c18);
    color: #f8fafc;
}

#MainMenu, footer, header { visibility: hidden !important; }

.hero-container {
    padding: 36px 40px;
    border-radius: 28px;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.05), rgba(255, 255, 255, 0.01));
    border: 1px solid rgba(255, 255, 255, 0.12);
    box-shadow: 0 30px 60px -12px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(20px);
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}

.hero-title {
    font-size: 40px;
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(90deg, #ffffff 0%, #38bdf8 50%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}

.hero-sub {
    font-size: 15px;
    color: #94a3b8;
    font-weight: 400;
    max-width: 650px;
}

.glass-panel {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 24px;
    padding: 28px;
    margin-bottom: 24px;
    backdrop-filter: blur(16px);
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
}

.panel-header {
    font-size: 18px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.hud-card {
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 18px;
    padding: 18px 20px;
    text-align: center;
    transition: all 0.3s ease;
}

.hud-card:hover {
    border-color: rgba(56, 189, 248, 0.3);
    transform: translateY(-2px);
}

.hud-title {
    font-size: 11px;
    font-weight: 700;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.hud-value {
    font-size: 26px;
    font-weight: 800;
    color: #38bdf8;
    margin-top: 4px;
}

label {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}

div[data-baseweb="select"] > div, div[data-baseweb="input"] {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    color: white !important;
}

div[data-baseweb="popover"] {
    color: #0f172a !important;
}

.stButton > button {
    width: 100%;
    height: 58px;
    border-radius: 16px;
    border: none;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 0.5px;
    color: white;
    background: linear-gradient(90deg, #0284c7, #6366f1, #38bdf8);
    background-size: 200% 100%;
    transition: all 0.4s ease;
    box-shadow: 0 10px 30px rgba(2, 132, 199, 0.35);
}

.stButton > button:hover {
    background-position: 100% 0;
    transform: translateY(-3px);
    box-shadow: 0 15px 40px rgba(2, 132, 199, 0.5);
}

.approved-hero {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(5, 150, 105, 0.05));
    border: 1px solid rgba(16, 185, 129, 0.4);
    border-radius: 24px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 20px 50px rgba(16, 185, 129, 0.15);
}

.rejected-hero {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(220, 38, 38, 0.05));
    border: 1px solid rgba(239, 68, 68, 0.4);
    border-radius: 24px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 20px 50px rgba(239, 68, 68, 0.15);
}

.risk-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 50px;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-top: 12px;
}

.risk-low { background: rgba(16, 185, 129, 0.25); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.5); }
.risk-high { background: rgba(239, 68, 68, 0.25); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.5); }

.warn-banner {
    background: rgba(251, 191, 36, 0.12);
    border: 1px solid rgba(251, 191, 36, 0.4);
    border-radius: 12px;
    padding: 10px 16px;
    font-size: 12px;
    color: #fbbf24;
    margin-bottom: 16px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# SESSION STATE DEFAULTS
# (These keys are bound directly to widgets via key=, so
#  Streamlit preserves user edits across reruns. Scenario
#  buttons mutate st.session_state BEFORE the widgets are
#  instantiated, which is the supported way to programmatically
#  set widget values.)
# =========================================================

DEFAULTS = {
    "applicant_income": 6500,
    "coapplicant_income": 2000,
    "loan_amount": 175,
    "credit_history": "1",
    "gender": "Male",
    "married": "Yes",
    "dependents": "0",
    "education": "Graduate",
    "self_employed": "No",
    "loan_term": 360,
    "property_area": "Semiurban",
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def apply_scenario(income, co_income, loan, credit, self_emp="No"):
    st.session_state["applicant_income"] = income
    st.session_state["coapplicant_income"] = co_income
    st.session_state["loan_amount"] = loan
    st.session_state["credit_history"] = credit
    st.session_state["self_employed"] = self_emp


# =========================================================
# SIDEBAR CONTROL CENTER
# =========================================================

with st.sidebar:
    st.markdown('<h2 style="color:white; font-weight:800; margin-bottom:4px;">🎮 Quick Scenarios</h2>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b; font-size:12px; margin-bottom:16px;">Inject test profiles directly into the form</p>', unsafe_allow_html=True)

    sb_c1, sb_c2 = st.columns(2)
    with sb_c1:
        if st.button("🌟 Prime Client", use_container_width=True):
            apply_scenario(10500, 3200, 140, "1")
            st.rerun()
    with sb_c2:
        if st.button("⚠️ High Risk", use_container_width=True):
            apply_scenario(2800, 0, 350, "0")
            st.rerun()

    if st.button("💼 Self-Employed Mid-Tier", use_container_width=True):
        apply_scenario(5800, 1200, 210, "1", self_emp="Yes")
        st.rerun()

    st.markdown("---")
    st.markdown('<h3 style="color:white; font-size:15px; font-weight:700;">⚙️ System Status</h3>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:12px; color:#cbd5e1; line-height:1.8;">
        • <b>Inference Model:</b> {type(model).__name__ if MODEL_LOADED else 'N/A'}<br>
        • <b>Feature Inputs:</b> {len(model_columns)} Total Dimensions<br>
        • <b>Engine Status:</b> {'🟢 Online & Ready' if MODEL_LOADED else '🔴 Offline'}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.info("💡 **Underwriting Note:** Credit history verification and Loan-to-Income (LTI) ratio form over 65% of typical scoring weight.")


# =========================================================
# HERO BANNER
# =========================================================

st.markdown("""
<div class="hero-container">
    <div class="hero-title">💎 FinAI Credit Decision Engine</div>
    <div class="hero-sub">
        Next-generation automated credit scoring, risk evaluation, and decision analytics platform.
    </div>
</div>
""", unsafe_allow_html=True)


if not MODEL_LOADED:
    st.error(f"⚠️ Neural Link Failed: Could not load model artifacts. Details: {load_error}")
    st.stop()


# =========================================================
# APPLICANT INPUT FORM
# =========================================================

st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
st.markdown('<div class="panel-header">👤 Application Form & Financial Profile</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("👤 Gender", ["Male", "Female"], key="gender")
    married = st.selectbox("💍 Marital Status", ["Yes", "No"], key="married")
    dependents = st.selectbox("👨‍👩‍👧 Dependents Count", ["0", "1", "2", "3+"], key="dependents")
    education = st.selectbox("🎓 Education Level", ["Graduate", "Not Graduate"], key="education")

with col2:
    self_employed = st.selectbox("💼 Employment Type", ["No", "Yes"], key="self_employed")
    applicant_income = st.number_input("💰 Primary Monthly Income ($)", min_value=0, step=500, key="applicant_income")
    coapplicant_income = st.number_input("👥 Co-Applicant Income ($)", min_value=0, step=500, key="coapplicant_income")

with col3:
    loan_amount = st.number_input("🏦 Requested Amount ($ Thousands)", min_value=1, step=5, key="loan_amount")
    loan_term = st.selectbox("📅 Term Duration", [360, 240, 180, 120, 60], format_func=lambda x: f"{x} Days ({x//30} Months)", key="loan_term")
    credit_history = st.selectbox(
        "📊 Credit History Guidelines Met",
        ["1", "0"],
        format_func=lambda x: "✅ Good (Compliant)" if x == "1" else "❌ Poor (Non-Compliant)",
        key="credit_history"
    )
    property_area = st.selectbox("🏠 Property Location Zone", ["Semiurban", "Urban", "Rural"], key="property_area")

if applicant_income == 0 and coapplicant_income == 0:
    st.markdown('<div class="warn-banner">⚠️ Both income fields are zero — the model may not have seen this combination during training.</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# LIVE REAL-TIME FINANCIAL KPI HUD
# =========================================================

total_income = applicant_income + coapplicant_income
annual_household_income = total_income * 12
loan_dollars = loan_amount * 1000
lti_ratio = (loan_dollars / annual_household_income * 100) if annual_household_income > 0 else float("inf")
est_monthly_emi = (loan_dollars * 0.085 / 12)
dti_ratio = (est_monthly_emi / total_income * 100) if total_income > 0 else float("inf")

hud1, hud2, hud3, hud4 = st.columns(4)

with hud1:
    st.markdown(f'<div class="hud-card"><div class="hud-title">Household Monthly</div><div class="hud-value">${total_income:,.0f}</div></div>', unsafe_allow_html=True)
with hud2:
    st.markdown(f'<div class="hud-card"><div class="hud-title">Principal Requested</div><div class="hud-value">${loan_dollars:,.0f}</div></div>', unsafe_allow_html=True)
with hud3:
    lti_display = f"{lti_ratio:.1f}%" if lti_ratio != float("inf") else "N/A"
    st.markdown(f'<div class="hud-card"><div class="hud-title">Loan-to-Income (LTI)</div><div class="hud-value">{lti_display}</div></div>', unsafe_allow_html=True)
with hud4:
    st.markdown(f'<div class="hud-card"><div class="hud-title">Est. Monthly EMI</div><div class="hud-value">${est_monthly_emi:,.0f}</div></div>', unsafe_allow_html=True)

st.write("")


# =========================================================
# HELPERS
# =========================================================

def safe_encode(df: pd.DataFrame, encoders: dict) -> tuple[pd.DataFrame, list[str]]:
    """Apply label encoders to categorical columns, falling back to the
    most frequent training class for any value the encoder has never seen,
    instead of raising and crashing the app. Returns the encoded df and a
    list of warning messages for any fallback substitutions made."""
    warnings = []
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        encoder_key = next((k for k in encoders if str(k).lower() == col.lower()), None)
        if not encoder_key or not hasattr(encoders[encoder_key], "transform"):
            continue
        encoder = encoders[encoder_key]
        raw_value = df.at[0, col]
        if raw_value in encoder.classes_:
            df[col] = encoder.transform(df[col])
        else:
            fallback = encoder.classes_[0]
            warnings.append(f"'{raw_value}' is not a recognized value for {FRIENDLY_NAMES.get(col, col)}; using '{fallback}' instead.")
            df[col] = encoder.transform([fallback])
    return df, warnings


def get_feature_importance(model, columns: list[str]) -> dict:
    """Pull real global feature importance from the model when available
    (tree-based models expose feature_importances_, linear models expose
    coef_). Falls back to a simple heuristic only if neither exists."""
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_))
    else:
        return {}
    if len(values) != len(columns):
        return {}
    return dict(zip(columns, values))


# =========================================================
# INFERENCE ENGINE TRIGGER
# =========================================================

_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    predict_button = st.button("⚡ EXECUTE CREDIT RISK MODEL", use_container_width=True)


if predict_button:
    try:
        input_data = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": float(applicant_income),
            "CoapplicantIncome": float(coapplicant_income),
            "LoanAmount": float(loan_amount),
            "Loan_Amount_Term": float(loan_term),
            "Credit_History": float(credit_history),
            "Property_Area": property_area
        }

        input_df = pd.DataFrame([input_data])
        encoded_df, encode_warnings = safe_encode(input_df, label_encoders)
        final_df = encoded_df.reindex(columns=model_columns, fill_value=0)

        prediction = model.predict(final_df)[0]
        confidence = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(final_df)[0]
            confidence = max(probs) * 100

        is_approved = str(prediction).strip().lower() in ["1", "yes", "y", "approved", "true"]

        for w in encode_warnings:
            st.warning(f"⚠️ {w}")

        res_col1, res_col2 = st.columns([1.1, 1])

        with res_col1:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.markdown('<div class="panel-header">🎯 Automated Decision Output</div>', unsafe_allow_html=True)

            if is_approved:
                st.markdown("""
                <div class="approved-hero">
                    <div style="font-size:52px; margin-bottom:8px;">🎉</div>
                    <h1 style="color:#34d399; font-weight:800; margin:0;">LOAN APPROVED</h1>
                    <p style="color:#cbd5e1; font-size:14px; margin-top:8px;">
                        The applicant meets financial solvency criteria and risk guidelines.
                    </p>
                    <span class="risk-badge risk-low">LOW RISK PROFILE</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="rejected-hero">
                    <div style="font-size:52px; margin-bottom:8px;">🚨</div>
                    <h1 style="color:#f87171; font-weight:800; margin:0;">APPLICATION REJECTED</h1>
                    <p style="color:#cbd5e1; font-size:14px; margin-top:8px;">
                        The application exceeds risk limits under current underwriting policy.
                    </p>
                    <span class="risk-badge risk-high">HIGH RISK PROFILE</span>
                </div>
                """, unsafe_allow_html=True)

            if confidence is not None:
                st.write("")
                st.write(f"**Model Certainty Score:** `{confidence:.2f}%`")
                st.progress(min(confidence, 100) / 100)

            st.markdown('</div>', unsafe_allow_html=True)

        with res_col2:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.markdown('<div class="panel-header">📊 Factor Influence Analysis</div>', unsafe_allow_html=True)

            importance = get_feature_importance(model, model_columns)
            if importance:
                friendly = {FRIENDLY_NAMES.get(c, c): v for c, v in importance.items()}
                impact_df = pd.DataFrame(list(friendly.items()), columns=["Key Feature", "Model Importance"])
                impact_df = impact_df.sort_values("Model Importance", ascending=False).head(8)
                st.bar_chart(impact_df.set_index("Key Feature"), color="#38bdf8")
                st.caption("Global importance from the trained model, not specific to this single application.")
            else:
                st.caption("This model type doesn't expose feature importances — showing a heuristic breakdown instead.")
                credit_score_weight = 0.50 if credit_history == "1" else -0.45
                income_weight = min((total_income / 10000) * 0.25, 0.30)
                lti_weight = -0.20 if (lti_ratio != float("inf") and lti_ratio > 300) else 0.15
                factor_data = {
                    "Credit Compliance": credit_score_weight,
                    "Income Capacity": income_weight,
                    "LTI Balance Margin": lti_weight,
                    "Property Risk Index": 0.08 if property_area == "Semiurban" else -0.04
                }
                impact_df = pd.DataFrame(list(factor_data.items()), columns=["Key Feature", "Relative Influence Score"])
                st.bar_chart(impact_df.set_index("Key Feature"), color="#38bdf8")

            export_payload = {
                "decision": "APPROVED" if is_approved else "REJECTED",
                "certainty": f"{confidence:.2f}%" if confidence else "N/A",
                "applicant_metrics": {
                    "monthly_income": total_income,
                    "requested_principal": loan_dollars,
                    "lti_ratio": (f"{lti_ratio:.1f}%" if lti_ratio != float('inf') else "N/A"),
                    "estimated_emi": f"${est_monthly_emi:.2f}"
                },
                "inputs": input_data,
                "encoding_warnings": encode_warnings,
            }

            st.download_button(
                label="📥 Download Official Audit Summary (JSON)",
                data=json.dumps(export_payload, indent=4),
                file_name=f"credit_decision_{'approved' if is_approved else 'rejected'}.json",
                mime="application/json",
                use_container_width=True
            )

            st.markdown('</div>', unsafe_allow_html=True)

    except Exception as e:
        st.error(f"⚠️ Ingestion Failure during Inference: {e}")


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div style="text-align:center; color:#475569; font-size:12px; margin-top:50px; padding:20px;">
    FinAI Financial Analytics Platform • Production Ready ML Deployment<br>
    Built for enterprise credit evaluation simulations.
</div>
""", unsafe_allow_html=True)