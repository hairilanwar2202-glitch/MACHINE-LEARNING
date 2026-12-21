import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title='Deteksi Kerusakan Motor', page_icon='🏍️')


@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).parent / 'model_motor.pkl')


model = muat_model()

SARAN = {
    'Normal': 'Tidak terlihat pola kerusakan. Lanjutkan servis berkala.',
    'Busi': 'Periksa kondisi busi dan sistem pengapian.',
    'Aki/Kelistrikan': 'Periksa tegangan aki, terminal, dan sistem pengisian.',
    'Sistem Bahan Bakar': 'Periksa injektor/karburator, filter, dan pompa bensin.',
    'CVT': 'Periksa V-belt, roller, dan kampas ganda.',
    'Overheat/Oli': 'Matikan mesin jika sangat panas, lalu periksa oli dan pendingin.',
}
GEJALA = {
    'susah_starter': 'Susah distarter',
    'mesin_brebet': 'Mesin brebet',
    'suara_kasar': 'Suara mesin kasar',
    'tarikan_berat': 'Tarikan berat',
    'asap_putih': 'Keluar asap putih',
    'getaran_cvt': 'Getaran di area CVT',
}

st.title('🏍️ Deteksi Kerusakan Motor')
st.caption('Model dilatih dengan data simulasi. Bukan pengganti pemeriksaan mekanik.')

with st.form('diagnosis'):
    st.subheader('Hasil pengukuran')
    data = {
        'tegangan_aki': st.slider('Tegangan aki (V)', 9.0, 14.0, 12.6, 0.1),
        'suhu_mesin': st.slider('Suhu mesin (°C)', 60, 140, 90),
        'rpm_idle': st.slider('RPM idle', 800, 2600, 1600),
        'konsumsi_bbm': st.slider('Konsumsi BBM (km/liter)', 25, 60, 48),
        'km_sejak_servis': st.slider('Km sejak servis terakhir', 0, 8000, 2000),
    }
    st.subheader('Gejala')
    for kunci, label in GEJALA.items():
        data[kunci] = int(st.checkbox(label))
    kirim = st.form_submit_button('Diagnosis')

if kirim:
    X = pd.DataFrame([data])[list(model.feature_names_in_)]
    hasil = model.predict(X)[0]
    st.success(f'Perkiraan: **{hasil}**')
    st.info(SARAN[hasil])
    if hasattr(model, 'predict_proba'):
        peluang = pd.Series(model.predict_proba(X)[0], index=model.classes_)
        st.bar_chart(peluang, horizontal=True)
