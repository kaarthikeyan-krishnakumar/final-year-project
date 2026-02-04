import streamlit as st
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import tempfile

# ----------------------------------
# Helper Functions
# ----------------------------------

def confidence_score(final_risk):
    return min(abs(final_risk - 0.5) * 2, 1.0)

def risk_meter(score):
    st.write("**Risk Level Meter**")
    st.progress(score)

    if score < 0.4:
        st.success("Low Risk")
    elif score < 0.75:
        st.warning("Medium Risk")
    else:
        st.error("High Risk")

def decision_badge(decision):
    if decision == "Authentic":
        return "<span style='background-color:#d4edda;color:#155724;padding:6px 12px;border-radius:8px;font-weight:bold;'>✔ Authentic</span>"
    elif decision == "Potentially Inauthentic":
        return "<span style='background-color:#fff3cd;color:#856404;padding:6px 12px;border-radius:8px;font-weight:bold;'>⚠ Potentially Inauthentic</span>"
    else:
        return "<span style='background-color:#f8d7da;color:#721c24;padding:6px 12px;border-radius:8px;font-weight:bold;'>✖ Inauthentic</span>"

def generate_pdf(profile):
    buffer = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")

    c = canvas.Canvas(buffer.name, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 50, "Fake Profile Detection Report")

    c.setFont("Helvetica", 12)
    y = height - 100

    lines = [
        f"User ID: {profile['userId']}",
        f"Behavioral Risk Score: {round(profile['risk_score'], 3)}",
        f"Temporal Risk (Always Online Ratio): {round(profile['always_online_ratio'], 3)}",
        f"Final Risk Score: {round(profile['final_risk_score'], 3)}",
        f"Decision: {profile['final_decision']}"
    ]

    for line in lines:
        c.drawString(50, y, line)
        y -= 25

    c.setFont("Helvetica-Oblique", 10)
    c.drawString(50, y - 20, "Note: This report is generated using anonymized research data.")
    c.save()

    with open(buffer.name, "rb") as f:
        pdf_bytes = f.read()

    return pdf_bytes

# ----------------------------------
# Load Data
# ----------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("final_dataset.csv")

df = load_data()

# ----------------------------------
# UI
# ----------------------------------

st.set_page_config(page_title="Fake Profile Detection", layout="centered")

st.title("🔍 Fake Profile Detection Demo (LOVOO 💕) Dating App")
st.write("Behavioral + Temporal Risk-Based Classification")
st.divider()

# ----------------------------------
# RANDOM PROFILE DEMO
# ----------------------------------

st.subheader("🎲 Random Profile Prediction")

if st.button("Pick Random Profile"):
    row = df.sample(1).iloc[0]

    st.markdown(f"""
    - **User ID:** `{row['userId']}`
    - **Behavioral Risk Score:** {round(row['risk_score'], 3)}
    - **Temporal Risk (Always Online Ratio):** {round(row['always_online_ratio'], 3)}
    - **Final Risk Score:** {round(row['final_risk_score'], 3)}
    - **Decision:** {decision_badge(row['final_decision'])}
    """, unsafe_allow_html=True)

    # Confidence bar
    conf = confidence_score(row['final_risk_score'])
    st.write("**Prediction Confidence**")
    st.progress(conf)
    st.write(f"{int(conf * 100)}% confidence")

    # Risk meter
    risk_meter(row['final_risk_score'])

    # ✅ PDF Export (CORRECT)
    pdf_bytes = generate_pdf(row)

    st.download_button(
        label="📄 Download Random Profile PDF",
        data=pdf_bytes,
        file_name="random_profile_report.pdf",
        mime="application/pdf"
    )
st.divider()

# ----------------------------------
# MANUAL PROFILE DEMO
# ----------------------------------

st.subheader("🎯 Check a Specific Profile")

user_id_input = st.text_input("Enter User ID")

if st.button("Predict Profile"):
    result = df[df['userId'] == user_id_input]

    if result.empty:
        st.error("User ID not found in dataset.")
    else:
        row = result.iloc[0]

        st.markdown(f"""
        - **User ID:** `{row['userId']}`
        - **Behavioral Risk Score:** {round(row['risk_score'], 3)}
        - **Temporal Risk (Always Online Ratio):** {round(row['always_online_ratio'], 3)}
        - **Final Risk Score:** {round(row['final_risk_score'], 3)}
        - **Decision:** {decision_badge(row['final_decision'])}
        """, unsafe_allow_html=True)

        # Confidence bar
        conf = confidence_score(row['final_risk_score'])
        st.write("**Prediction Confidence**")
        st.progress(conf)
        st.write(f"{int(conf * 100)}% confidence")

        # Risk meter
        risk_meter(row['final_risk_score'])

        # ✅ PDF Export (CORRECT)
        pdf_bytes = generate_pdf(row)

        st.download_button(
            label="📄 Download Selected Profile PDF",
            data=pdf_bytes,
            file_name="selected_profile_report.pdf",
            mime="application/pdf"
        )

st.divider()
st.caption("⚠️ This is a research prototype using anonymized dataset")
