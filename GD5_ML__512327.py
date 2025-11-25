import streamlit as st
import numpy as np
import pickle

# Konfigurasi Halaman
st.set_page_config(
    page_title="Ames Housing Prediction",
    page_icon="🌸",
    layout="centered"
)

# Judul dan Deskripsi
st.markdown("""
    <h2 style='text-align:center; color:#4A90E2;'>
    🏠 Ames Housing Price Prediction
    </h2>
    <p style='text-align:center; color:gray; font-size:17px;'>
    Input manual fitur → Prediksi harga rumah (USD & IDR)
    </p>
    <br>
""", unsafe_allow_html=True)

# Load Model
try:
    package = pickle.load(open("RFREG_model.pkl", "rb"))
except Exception:
    st.error("❌ File RFREG_model.pkl tidak ditemukan. Pastikan file berada di folder yang sama dengan app.py.")
    st.stop()

# Mengambil komponen dari package
model = package["model"]
MODEL_MAE_TRAIN = package["mae_train"]
MODEL_MAE_TEST = package["mae_test"]
MODEL_R2_TRAIN = package["r2_train"]
MODEL_R2_TEST = package["r2_test"]

st.header("📝 Input Fitur Rumah")

# Input User
overall_qual = st.slider("Overall Quality (1 - 10)", 1, 10, 5)
overall_cond = st.slider("Overall Condition (1 - 9)", 1, 9, 5)
central_air = st.selectbox("Central Air", ["Yes", "No"])
gr_liv_area = st.number_input("Gr Liv Area (sqft)", 200, 7000, 1500)
total_bsmt_sf = st.number_input("Total Basement SF", 0, 3000, 800)

# Preprocessing
central_air_val = 1 if central_air == "Yes" else 0

# Membentuk array input (Perbaikan indentasi utama di sini)
features = np.array([[
    overall_qual,
    overall_cond,
    gr_liv_area,
    central_air_val,
    total_bsmt_sf
]])

# --- Tambahan: Kode untuk menampilkan Tombol Prediksi ---
if st.button("Prediksi Harga"):
    prediction = model.predict(features)[0]
    st.success(f"Estimasi Harga: ${prediction:,.2f}")
