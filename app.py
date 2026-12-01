from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Bank Customer Churn",
    page_icon="",
    layout="centered"
)

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.markdown("""
<style>
.stApp {background-color: #f5f9ff;}
.block-container {max-width: 850px; padding-top: 2rem;}
h1 {color: #183b63; font-weight: 750;}
h2, h3 {color: #244d75;}
div[data-testid="stForm"] {
    background-color: #ffffff;
    border: 1px solid #d5e5f3;
    border-radius: 12px;
    padding: 20px;
}
div[data-baseweb="select"] > div, div[data-testid="stNumberInput"] {
    border-radius: 8px;
}
div.stFormSubmitButton > button {
    background-color: #397fa8;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}
div.stFormSubmitButton > button:hover {
    background-color: #245e85;
    color: white;
}
div[data-testid="stAlert"] {border-radius: 9px;}
.footer {
    text-align: center;
    color: #8299ae;
    font-size: 12px;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

col1, col2 = st.columns([5, 1])

with col1:
    st.title("Klasifikasi Bank Customer Churn")
    st.write(
        "Aplikasi untuk memperkirakan kemungkinan nasabah "
        "meninggalkan bank berdasarkan data nasabah."
    )

with col2:
    st.markdown("""
    <div style="padding-top:12px;">
    <svg width="115" height="110" viewBox="0 0 150 140"
         xmlns="http://www.w3.org/2000/svg">
      <circle cx="76" cy="68" r="60" fill="#e4f1fb"/>
      <rect x="35" y="52" width="82" height="58" rx="5" fill="#244d75"/>
      <path d="M29 52 L76 25 L123 52 Z" fill="#397fa8"/>
      <rect x="44" y="61" width="10" height="38" fill="#ffffff"/>
      <rect x="71" y="61" width="10" height="38" fill="#ffffff"/>
      <rect x="98" y="61" width="10" height="38" fill="#ffffff"/>
      <rect x="30" y="104" width="92" height="8" rx="2" fill="#579bc4"/>
      <circle cx="119" cy="35" r="19" fill="#cceee8"/>
      <path d="M110 35 L117 42 L129 27"
            fill="none" stroke="#268b79" stroke-width="4"
            stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
    </div>
    """, unsafe_allow_html=True)

st.subheader("Data Nasabah")
st.write("Masukkan informasi nasabah berikut untuk melakukan prediksi.")

with st.form("form_prediksi"):
    credit_score = st.number_input(
        "Credit Score", min_value=350, max_value=850, value=650
    )
    geography = st.selectbox("Negara", ["France", "Germany", "Spain"])
    gender = st.selectbox("Jenis Kelamin", ["Female", "Male"])
    age = st.number_input("Usia", min_value=18, max_value=92, value=35)
    tenure = st.number_input(
        "Lama Menjadi Nasabah (Tahun)",
        min_value=0, max_value=10, value=5
    )
    balance = st.number_input(
        "Saldo Rekening",
        min_value=0.0, max_value=250898.09, value=75000.0, step=1000.0
    )
    num_of_products = st.selectbox("Jumlah Produk Bank", [1, 2, 3, 4])
    has_card = st.selectbox("Memiliki Kartu Kredit", ["Ya", "Tidak"])
    is_active = st.selectbox("Nasabah Aktif", ["Ya", "Tidak"])
    estimated_salary = st.number_input(
        "Estimasi Gaji Tahunan",
        min_value=0.0, max_value=200000.0, value=100000.0, step=1000.0
    )
    submit = st.form_submit_button("Prediksi Customer Churn")

if submit:
    model = load_model()
    data = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_of_products,
        "HasCrCard": int(has_card == "Ya"),
        "IsActiveMember": int(is_active == "Ya"),
        "EstimatedSalary": estimated_salary
    }])

    hasil = int(model.predict(data)[0])
    probabilitas = float(model.predict_proba(data)[0][1]) * 100

    st.subheader("Hasil Klasifikasi")
    if hasil == 1:
        st.error("Churn (Nasabah Berpotensi Keluar)")
    else:
        st.success("Tidak Churn (Nasabah Berpotensi Tetap)")

    st.write("**Kode:**", hasil)
    st.write(f"**Probabilitas Churn:** {probabilitas:.2f}%")

st.markdown("""
<div class="footer">
    Klasifikasi Bank Customer Churn | Random Forest
</div>
""", unsafe_allow_html=True)
