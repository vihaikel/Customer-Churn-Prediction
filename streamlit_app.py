from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "best_model.joblib"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Artifact model tidak ditemukan: {MODEL_PATH}. "
            "Jalankan cell training dan simpan model terlebih dahulu."
        )
    return joblib.load(MODEL_PATH)


st.set_page_config(
    page_title="Prediksi Churn Pelanggan",
    page_icon="??",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        width: 100%;
        max-width: none;
        padding: 2rem 2.5rem 3rem;
    }
    h1 {
        font-size: 2.8rem !important;
        margin-bottom: 0.4rem;
    }
    [data-testid="stWidgetLabel"] p {
        font-size: 1.2rem;
        font-weight: 600;
        margin-bottom: 0.45rem;
    }
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stNumberInput"] input {
        min-height: 3.75rem;
        height: 3.75rem;
        font-size: 1.2rem;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        min-height: 3.75rem;
        font-size: 1.2rem;
    }
    [data-testid="stNumberInput"],
    [data-testid="stSelectbox"] {
        margin-bottom: 1rem;
    }
    [data-testid="stForm"] {
        padding: 1.5rem 1.75rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 1rem;
    }
    [data-testid="stFormSubmitButton"] button {
        min-height: 3.25rem;
        font-size: 1.1rem;
        font-weight: 600;
    }
    @media (max-width: 800px) {
        .block-container {
            padding: 1.25rem 1rem 2rem;
        }
        h1 {
            font-size: 2.1rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Prediksi Churn Pelanggan")
st.write(
    "Masukkan informasi pelanggan untuk melihat prediksi churn dari model."
)

try:
    model = load_model()
except Exception as error:
    st.error(f"Model gagal dimuat: {error}")
    st.stop()

with st.form("form_prediksi_churn"):
    st.subheader("Informasi pelanggan")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Usia", min_value=18, max_value=65, value=35, step=1)
        gender = st.selectbox("Gender", ["Female", "Male"])
        tenure = st.number_input("Lama berlangganan (bulan)", min_value=1, max_value=60, value=24, step=1)
        usage_frequency = st.number_input("Frekuensi penggunaan", min_value=1, max_value=30, value=15, step=1)
        subscription_type = st.selectbox(
            "Jenis langganan", ["Basic", "Standard", "Premium"]
        )

    with col2:
        contract_length = st.selectbox(
            "Durasi kontrak", ["Monthly", "Quarterly", "Annual"]
        )
        support_calls = st.number_input("Jumlah panggilan dukungan", min_value=0, max_value=10, value=3, step=1)
        payment_delay = st.number_input("Keterlambatan pembayaran (hari)", min_value=0, max_value=30, value=10, step=1)
        total_spend = st.number_input("Total pengeluaran", min_value=100, max_value=1000, value=600, step=10)
        last_interaction = st.number_input("Hari sejak interaksi terakhir", min_value=1, max_value=30, value=14, step=1)

    submitted = st.form_submit_button(
        "Prediksi churn", type="primary", use_container_width=True
    )

if submitted:
    customer = pd.DataFrame([{
        "Age": age,
        "Tenure": tenure,
        "Usage Frequency": usage_frequency,
        "Support Calls": support_calls,
        "Payment Delay": payment_delay,
        "Total Spend": total_spend,
        "Last Interaction": last_interaction,
        "Gender": gender,
        "Subscription Type": subscription_type,
        "Contract Length": contract_length,
    }])

    prediction = model.predict(customer)[0]
    is_churn = prediction == 1

    st.divider()
    st.subheader("Hasil prediksi")
    if is_churn:
        st.warning("Status pelanggan: berisiko churn")
    else:
        st.success("Status pelanggan: tidak diprediksi churn")

    estimator = model.named_steps.get("model")
    if estimator is not None and hasattr(estimator, "predict_proba"):
        classes = list(estimator.classes_)
        if 1 in classes:
            churn_probability = float(
                model.predict_proba(customer)[0][classes.index(1)]
            )
            st.metric("Probabilitas churn", f"{churn_probability:.1%}")
            st.progress(churn_probability)
        else:
            st.info("Model tidak memiliki kelas target 1 untuk menghitung probabilitas churn.")
    else:
        st.info("Model ini tidak menyediakan probabilitas prediksi.")
