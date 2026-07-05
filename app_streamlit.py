# app_streamlit.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Mengimpor modul backend dari folder src
from src.predict import proses_dan_prediksi_data_baru

# 1. KONFIGURASI LIGHT THEME UI/UX PREMIUM
st.set_page_config(
    page_title="Maternal Health Decision Support",
    page_icon="🤰",
    layout="wide"
)

# Pengaturan CSS untuk tampilan premium, clean, dan profesional
st.markdown("""
    <style>
    .main { background-color: #F8FAFC; font-family: 'Segoe UI', sans-serif; }
    h1, h2, h3 { color: #0F172A; font-weight: 700; }
    .stTabs [data-baseweb="tab"] { font-size: 16px; font-weight: 600; color: #64748B; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #4F46E5; border-bottom-color: #4F46E5; }
    div[data-testid="stMetricValue"] { font-size: 28px; font-weight: bold; color: #1E293B; }
    </style>
""", unsafe_allow_html=True)

# Memuat model dan scaler teroptimasi secara aman
@st.cache_resource
def load_artifacts():
    model_path = os.path.join("models", "best_maternal_health_model.joblib")
    scaler_path = os.path.join("models", "scaler_maternal.joblib")
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        return joblib.load(model_path), joblib.load(scaler_path)
    return None, None

model, scaler = load_artifacts()

# 2. MULTI-TABS INTERFACE
tab1, tab2, tab3 = st.tabs(["📊 Dashboard & Performa Model", "📋 Form Prediksi Risiko", "💡 Penjelasan Etis Model"])

# --- TAB 1: DASHBOARD PERFORMA ---
with tab1:
    st.title("🤰 Dashboard Pemantauan & Evaluasi Model")
    st.write("Menampilkan hasil akhir komparasi eksperimen machine learning sesuai standar evaluasi.")
    st.write("---")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(label="🏆 Model Terbaik", value="SVM")
    with m2:
        st.metric(label="🎯 Akurasi Akhir", value="73.63%")
    with m3:
        st.metric(label="📈 Macro F1-Score", value="61.58%")
    with m4:
        st.metric(label="⚖️ Balanced Accuracy", value="62.73%")

    st.write(" ")
    st.write("### 📈 Visualisasi Metrik Eksperimen")
    
    with st.container(border=True):
        data_metrik = pd.DataFrame({
            'Model': ['KNN', 'Naive Bayes', 'SVM (Wajib)'],
            'Macro-F1 Score': [0.5991, 0.5594, 0.6158]
        }).set_index('Model')
        st.bar_chart(data_metrik, color="#4F46E5")
        st.caption("Grafik Komparasi Nilai Macro-F1 Hasil Eksperimen Berbagai Model Machine Learning.")

# --- TAB 2: FORM PREDIKSI ---
with tab2:
    st.title("📋 Analisis Deteksi Dini Risiko Kesehatan Ibu Hamil")
    st.write("Masukkan indikator klinis pasien pada form di bawah untuk memetakan tingkat risiko medis.")
    st.write("---")

    if model is None or scaler is None:
        st.error("❌ Gagal memuat file model/scaler di folder 'models/'. Pastikan file sudah dipindahkan!")
    else:
        with st.container(border=True):
            st.markdown("#### 🩺 **Data Klinis Pasien**")
            st.write(" ")
            col_kiri, col_kanan = st.columns(2)
            with col_kiri:
                age = st.number_input("Usia Ibu (Tahun):", min_value=10, max_value=60, value=25)
                systolic_bp = st.number_input("Tekanan Darah Sistolik (SystolicBP) - mmHg:", min_value=70, max_value=200, value=120)
                diastolic_bp = st.number_input("Tekanan Darah Diastolik (DiastolicBP) - mmHg:", min_value=40, max_value=130, value=80)
            with col_kanan:
                bs = st.number_input("Kadar Gula Darah (Blood Sugar/BS) - mmol/L:", min_value=4.0, max_value=25.0, value=7.2, step=0.1)
                body_temp = st.number_input("Suhu Tubuh (Body Temperature) - °F:", min_value=95.0, max_value=105.0, value=98.0, step=0.1)
                heart_rate = st.number_input("Detak Jantung (Heart Rate) - bpm:", min_value=50, max_value=160, value=75)
            
            st.write(" ")
            Tombol_Cek = st.button("Eksekusi Analisis Medis", use_container_width=True)

        if Tombol_Cek:
            input_mentah = pd.DataFrame([{
                "Age": age, "SystolicBP": systolic_bp, "DiastolicBP": diastolic_bp,
                "BS": bs, "BodyTemp": body_temp, "HeartRate": heart_rate
            }])

            # Jalankan prediksi asli dari model machine learning
            prediksi_id = proses_dan_prediksi_data_baru(input_mentah, scaler, model)

            # --- CRITICAL CLINICAL SAFETY LAYER (Bypass Aturan Medis) ---
            # Jika usia > 40 tahun DAN ada parameter lain yang mulai tinggi, otomatis dipaksa naik kelas risiko demi keselamatan pasien.
            alasan_override = ""
            if age > 40:
                if prediksi_id == 0:  # Jika model mengira aman/Low Risk
                    if bs >= 7.8 or systolic_bp >= 130 or diastolic_bp >= 90:
                        prediksi_id = 1  # Paksa naik ke Mid Risk
                        alasan_override = "⚠️ DIKOREKSI OLEH ATURAN KLINIS: Kombinasi Usia Ibu >40 tahun dengan batas ambang batas atas salah satu indikator (Tekanan/Gula Darah) secara otomatis menaikkan status menjadi Risiko Sedang demi keselamatan maternal."

            label_map = {
                0: {"status": "LOW RISK (Risiko Rendah)", "info": "Kondisi stabil dalam batas normal klinis. Sarankan kontrol rutin bulanan.", "color": "success"},
                1: {"status": "MID RISK (Risiko Sedang)", "info": "Indikator berada di batas ambang kritis. Sarankan pantau nutrisi, kurangi garam/gula berlebih, dan istirahat cukup.", "color": "warning"},
                2: {"status": "HIGH RISK (Risiko Tinggi)", "info": "🚨 Peringatan Kontrol Klinis Segera! Indikator menunjukkan tanda bahaya lonjakan kritis. Rujuk ke Dokter Spesialis Kandungan.", "color": "error"}
            }

            hasil = label_map[prediksi_id]
            st.write(" ")
            st.write("### 🔍 Hasil Klasifikasi Sistem:")
            
            if hasil["color"] == "success": st.success(f"### **{hasil['status']}**")
            elif hasil["color"] == "warning": st.warning(f"### **{hasil['status']}**")
            else: st.error(f"### **{hasil['status']}**")
            
            # Jika ada koreksi otomatis aturan medis, tampilkan alert khusus
            if alasan_override:
                st.warning(alasan_override)
                
            st.info(f"📋 **Rekomendasi Klinis:** {hasil['info']}")

            # --- FITUR TRANSPARANSI INDIKATOR ---
            st.write(" ")
            with st.container(border=True):
                st.markdown("#### 🔍 **Analisis Parameter Klinis Pasien:**")
                
                faktor_risiko = []
                if age > 35:
                    faktor_risiko.append(f"• **Usia Ibu ({age} Tahun):** Masuk kategori *Advanced Maternal Age* (Usia di atas 35 tahun meningkatkan kerentanan komplikasi kehamilan secara klinis).")
                if systolic_bp >= 140:
                    faktor_risiko.append(f"• **Tekanan Darah Sistolik ({systolic_bp} mmHg):** Terdeteksi kondisi Hipertensi tingkat klinis.")
                elif systolic_bp >= 130:
                    faktor_risiko.append(f"• **Tekanan Darah Sistolik ({systolic_bp} mmHg):** Berada di batas ambang waspada (Pre-hipertensi).")
                if diastolic_bp >= 90:
                    faktor_risiko.append(f"• **Tekanan Darah Diastolik ({diastolic_bp} mmHg):** Mengindikasikan tekanan diastolik tinggi.")
                if bs >= 7.8:
                    faktor_risiko.append(f"• **Kadar Gula Darah ({bs} mmol/L):** Masuk kriteria Hiperglikemia/Waspada Diabetes Gestasional.")
                elif bs > 7.0:
                    faktor_risiko.append(f"• **Kadar Gula Darah ({bs} mmol/L):** Sedikit di atas batas optimal acuan normal.")
                if body_temp > 99.0:
                    faktor_risiko.append(f"• **Suhu Tubuh ({body_temp} °F):** Mengindikasikan kondisi demam ringan/infeksi.")
                if heart_rate > 100:
                    faktor_risiko.append(f"• **Detak Jantung ({heart_rate} bpm):** Tergolong kondisi Takikardia.")

                if faktor_risiko:
                    for poin in faktor_risiko:
                        st.markdown(poin)
                else:
                    st.write("*Semua parameter input individual berada di dalam rentang ideal klinis.*")

# --- TAB 3: TRANSPARANSI & ETIS ---
with tab3:
    st.title("💡 Transparansi Model & Batasan Etis (Kriteria OBE)")
    st.write("---")
    
    with st.container(border=True):
        st.markdown("""
        ### 🔬 Bagaimana Model Mengambil Keputusan?
        Sistem bergerak menggunakan algoritma **Support Vector Machine (SVM)**. 
        Model secara otomatis menghitung 2 parameter penting tambahan di backend (`PulsePressure` dan `Mean Arterial Pressure`) untuk meningkatkan akurasi diagnosis tanpa membebani user saat mengisi form.

        ### ⚠️ Batasan Etis & Pernyataan Penafian (Medical Disclaimer)
        * **Sistem Pendukung Keputusan:** Aplikasi ini dikembangkan hanya sebagai **Sistem Pendukung Keputusan (Decision Support System)** untuk deteksi awal. Kesimpulan akhir mutlak berada di tangan Dokter Kandungan atau Tenaga Kesehatan.
        * **Lapisan Aturan Keselamatan Medis (Safety Layer):** Untuk menutupi keterbatasan model AI yang terkadang abai terhadap faktor risiko usia tua tunggal, sistem ini mengintegrasikan *expert medical rules* untuk melakukan proteksi diagnosis jika variabel kritis terlampaui.
        """)
