import streamlit as st
import requests
import plotly.graph_objects as go

import os
API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")
 
st.set_page_config(
    page_title="Churn Predictor",
    layout="wide",
    initial_sidebar_state="collapsed"
)
 
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');
 
* { box-sizing: border-box; }
 
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0a0a0f;
    color: #e8e8f0;
    font-family: 'Syne', sans-serif;
}
 
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 20% 0%, #1a0a2e 0%, #0a0a0f 60%);
}
 
h1, h2, h3 { font-family: 'Syne', sans-serif; font-weight: 800; }
 
.header-block {
    padding: 2.5rem 0 1.5rem 0;
    border-bottom: 1px solid #2a2a3a;
    margin-bottom: 2rem;
}
.header-block h1 {
    font-size: 2.8rem;
    letter-spacing: -1px;
    background: linear-gradient(135deg, #e8e8f0 30%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.header-block p {
    color: #6b6b8a;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    margin-top: 0.4rem;
    letter-spacing: 2px;
    text-transform: uppercase;
}
 
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 0.8rem;
    margin-top: 1.8rem;
}
 
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.72rem !important;
    color: #9090b0 !important;
    letter-spacing: 1px;
    text-transform: uppercase;
}
 
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] > div > div {
    background-color: #13131f !important;
    border: 1px solid #2a2a3a !important;
    border-radius: 6px !important;
    color: #e8e8f0 !important;
    font-family: 'Space Mono', monospace !important;
}
 
div[data-testid="stNumberInput"] input:focus,
div[data-testid="stSelectbox"] > div > div:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 2px rgba(167,139,250,0.15) !important;
}
 
div[data-testid="stSlider"] > div > div > div {
    background: linear-gradient(to right, #a78bfa, #7c3aed) !important;
}
 
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #7c3aed, #a78bfa) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.85rem 2rem !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 1px;
    cursor: pointer;
    transition: all 0.2s ease;
    margin-top: 1rem;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 25px rgba(124,58,237,0.4) !important;
}
 
.result-card {
    background: #13131f;
    border: 1px solid #2a2a3a;
    border-radius: 12px;
    padding: 2rem;
    margin-top: 1rem;
}
.result-card.churn {
    border-color: #ef4444;
    background: linear-gradient(135deg, #1f0f0f, #13131f);
}
.result-card.retain {
    border-color: #22c55e;
    background: linear-gradient(135deg, #0f1f0f, #13131f);
}
 
.verdict {
    font-size: 1.1rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-family: 'Space Mono', monospace;
}
.verdict.churn { color: #ef4444; }
.verdict.retain { color: #22c55e; }
 
.proba-big {
    font-size: 4rem;
    font-weight: 800;
    line-height: 1;
    margin: 0.3rem 0;
}
.proba-big.churn { color: #ef4444; }
.proba-big.retain { color: #22c55e; }
 
.proba-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #6b6b8a;
    letter-spacing: 2px;
    text-transform: uppercase;
}
 
.divider {
    border: none;
    border-top: 1px solid #2a2a3a;
    margin: 1.5rem 0;
}
 
[data-testid="stSelectbox"] svg { fill: #a78bfa !important; }
 
div[data-baseweb="select"] > div {
    background-color: #13131f !important;
    border-color: #2a2a3a !important;
}
 
.stAlert { border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)
 
 
# ── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-block">
    <h1>⚡ Churn Predictor</h1>
    <p>Réalisé par ASLOUN Othman</p>
</div>
""", unsafe_allow_html=True)
 
col_form, col_spacer, col_result = st.columns([2, 0.2, 1.5])
 
with col_form:
    st.markdown('<div class="section-label">Customer Profile</div>', unsafe_allow_html=True)
 
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
    with c2:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.5, step=0.5)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure * monthly_charges), step=1.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
 
    st.markdown('<div class="section-label">Services</div>', unsafe_allow_html=True)
 
    c3, c4 = st.columns(2)
    with c3:
        phone = st.selectbox("Phone Service", ["No", "Yes"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet"])
        online_bak = st.selectbox("Online Backup", ["No", "Yes", "No internet"])
    with c4:
        device = st.selectbox("Device Protection", ["No", "Yes", "No internet"])
        tech = st.selectbox("Tech Support", ["No", "Yes", "No internet"])
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet"])
        movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet"])
        paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
 
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
 
    predict_btn = st.button("RUN PREDICTION →")
 
 
# ── Encoding helpers ─────────────────────────────────────────────────────────
def yn(v): return 1 if v == "Yes" else 0
def ml(v): return {"No": 0, "Yes": 1, "No phone service": 2}.get(v, 0)
def inet(v): return {"DSL": 0, "Fiber optic": 1, "No": 2}.get(v, 0)
def inet_svc(v): return {"No": 0, "Yes": 1, "No internet service": 2}.get(v, 0)
def contract_enc(v): return {"Month-to-month": 0, "One year": 1, "Two year": 2}.get(v, 0)
def payment_enc(v): return {
    "Bank transfer (automatic)": 0,
    "Credit card (automatic)": 1,
    "Electronic check": 2,
    "Mailed check": 3
}.get(v, 0)
 
 
with col_result:
    st.markdown('<div class="section-label">Prediction</div>', unsafe_allow_html=True)
 
    if predict_btn:
        payload = {
            "gender": 1 if gender == "Male" else 0,
            "SeniorCitizen": yn(senior),
            "Partner": yn(partner),
            "Dependents": yn(dependents),
            "tenure": tenure,
            "PhoneService": yn(phone),
            "MultipleLines": ml(multiple_lines),
            "InternetService": inet(internet),
            "OnlineSecurity": inet_svc(online_sec),
            "OnlineBackup": inet_svc(online_bak),
            "DeviceProtection": inet_svc(device),
            "TechSupport": inet_svc(tech),
            "StreamingTV": inet_svc(tv),
            "StreamingMovies": inet_svc(movies),
            "Contract": contract_enc(contract),
            "PaperlessBilling": yn(paperless),
            "PaymentMethod": payment_enc(payment),
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
 
        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
            result = response.json()
            churn = result["churn"]
            proba = result["churn_probability"]
 
            css_class = "churn" if churn else "retain"
            verdict = "WILL CHURN" if churn else "WILL RETAIN"
            pct = f"{proba * 100:.1f}%"
 
            st.markdown(f"""
            <div class="result-card {css_class}">
                <div class="verdict {css_class}">{verdict}</div>
                <div class="proba-big {css_class}">{pct}</div>
                <div class="proba-label">churn probability</div>
                <hr class="divider">
            </div>
            """, unsafe_allow_html=True)
 
            # Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                number={"suffix": "%", "font": {"size": 28, "color": "#e8e8f0", "family": "Space Mono"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#6b6b8a", "tickfont": {"color": "#6b6b8a", "size": 10}},
                    "bar": {"color": "#ef4444" if churn else "#22c55e", "thickness": 0.25},
                    "bgcolor": "#13131f",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 40], "color": "#1a2a1a"},
                        {"range": [40, 70], "color": "#2a2a1a"},
                        {"range": [70, 100], "color": "#2a1a1a"},
                    ],
                    "threshold": {
                        "line": {"color": "#a78bfa", "width": 2},
                        "thickness": 0.75,
                        "value": 50
                    }
                }
            ))
            fig.update_layout(
                height=220,
                margin=dict(t=20, b=10, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#e8e8f0"}
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
 
            # Risk factors summary
            st.markdown('<div class="section-label">Key Risk Signals</div>', unsafe_allow_html=True)
            signals = []
            if contract == "Month-to-month": signals.append("Month-to-month contract")
            if internet == "Fiber optic": signals.append("Fiber optic service")
            if yn(online_sec) == 0 and internet != "No": signals.append("No online security")
            if yn(tech) == 0 and internet != "No": signals.append("No tech support")
            if tenure < 12: signals.append(f"Low tenure ({tenure} months)")
            if monthly_charges > 70: signals.append(f"High monthly charges (${monthly_charges:.0f})")
            if payment == "Electronic check": signals.append("Electronic check payment")
 
            if signals:
                for s in signals[:4]:
                    st.markdown(f"<div style='font-family: Space Mono, monospace; font-size: 0.75rem; color: #9090b0; padding: 0.3rem 0; border-bottom: 1px solid #1e1e2e;'>{s}</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div style='font-family: Space Mono, monospace; font-size: 0.75rem; color: #22c55e;'>No major risk signals detected</div>", unsafe_allow_html=True)
 
        except requests.exceptions.ConnectionError:
            st.error("API unreachable — make sure uvicorn is running on port 8000")
        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.markdown("""
        <div style="
            border: 1px dashed #2a2a3a;
            border-radius: 12px;
            padding: 3rem 2rem;
            text-align: center;
            color: #3a3a5a;
            font-family: Space Mono, monospace;
            font-size: 0.75rem;
            letter-spacing: 2px;
        ">
            FILL THE FORM<br>AND RUN PREDICTION
        </div>
        """, unsafe_allow_html=True)