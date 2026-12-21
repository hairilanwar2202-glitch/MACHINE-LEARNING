import json

import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title='Deteksi Kerusakan Motor', page_icon='🏍️', layout='wide')
DIR = Path(__file__).parent
PEMBUAT = 'Nama Kamu • NPM .........'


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

ANGKA = ['tegangan_aki', 'suhu_mesin', 'rpm_idle', 'konsumsi_bbm', 'km_sejak_servis']


@st.cache_data
def muat_info():
    metrik = json.loads((DIR / 'metrik.json').read_text())
    return metrik, pd.read_csv(DIR / 'Data' / 'motor.csv')


info, df = muat_info()


def kartu(daftar):
    for kol, (judul, isi) in zip(st.columns(len(daftar)), daftar):
        kol.markdown(f'<div class="card"><h4>{judul}</h4><p>{isi}</p></div>', unsafe_allow_html=True)


st.markdown("""<style>
.hero {background: linear-gradient(135deg,#ea580c,#b91c1c); color: white; text-align: center;
  padding: 44px 24px; border-radius: 28px; margin-bottom: 18px;}
.hero h1, .hero p {color: white; margin: 0;}
.card {background: white; border: 1px solid #fde3d0; border-radius: 18px; padding: 18px;
  margin-bottom: 14px; box-shadow: 0 6px 18px rgba(124,45,18,.07); height: 100%;}
.card h4 {margin: 0 0 6px 0;} .card p {margin: 0; color: #4b5563;}
</style>
<div class="hero"><h1>🏍️ Cek Motor</h1><p>Perkiraan awal kerusakan sepeda motor dengan machine learning</p></div>""",
            unsafe_allow_html=True)

terbaik = info['terbaik']
m = info['metrik'][terbaik]
for kol, (label, nilai) in zip(st.columns(4), [('Data latih + uji', info['n_data']), ('Jenis kondisi', len(info['kelas'])),
                                               ('Akurasi (simulasi)', f"{m['akurasi']:.1%}"), ('Model', terbaik)]):
    kol.metric(label, nilai, border=True)

tab1, tab2, tab3, tab4 = st.tabs(['🔍 Diagnosis', '🔧 Jenis Kerusakan', '🧾 Panduan Indikator', '🧠 Tentang Model'])

with tab1:
    kartu([('1. Isi data', 'Masukkan hasil pengukuran dan centang gejala.'),
           ('2. Klik Diagnosis', 'Model membandingkan data dengan pola yang dipelajari.'),
           ('3. Baca hasil', 'Lihat perkiraan, peluang, dan saran pemeriksaan.')])
    with st.form('diagnosis'):
        a, b = st.columns(2)
        a.subheader('Pengukuran')
        data = {
            'tegangan_aki': a.slider('Tegangan aki (V)', 9.0, 14.0, 12.6, 0.1),
            'suhu_mesin': a.slider('Suhu mesin (°C)', 60, 140, 90),
            'rpm_idle': a.slider('RPM idle', 800, 2600, 1600),
            'konsumsi_bbm': a.slider('Konsumsi BBM (km/liter)', 25, 60, 48),
            'km_sejak_servis': a.slider('Km sejak servis terakhir', 0, 8000, 2000),
        }
        b.subheader('Gejala')
        for kunci, label in GEJALA.items():
            data[kunci] = int(b.checkbox(label))
        if st.form_submit_button('Diagnosis', type='primary', width='stretch'):
            st.session_state['input'] = data

    if 'input' in st.session_state:
        masukan = st.session_state['input']
        X = pd.DataFrame([masukan])[list(model.feature_names_in_)]
        hasil = model.predict(X)[0]
        (st.success if hasil == 'Normal' else st.error)(f'Perkiraan: **{hasil}**')
        st.info(SARAN[hasil])
        if hasattr(model, 'predict_proba'):
            peluang = pd.Series(model.predict_proba(X)[0], index=model.classes_, name='Peluang')
            st.bar_chart(peluang, horizontal=True)

        st.subheader('Catatan dari data kamu')
        if masukan['tegangan_aki'] < 12.0:
            st.warning('Tegangan aki di bawah 12 V, cek aki dan pengisian.')
        if masukan['suhu_mesin'] > 110:
            st.warning('Suhu mesin tinggi. Istirahatkan mesin.')
        if masukan['km_sejak_servis'] > 4000:
            st.warning('Sudah lama sejak servis terakhir.')

        st.subheader('Bandingkan dengan rata-rata motor Normal (data simulasi)')
        normal = df[df['kerusakan'] == 'Normal'][ANGKA].mean()
        st.dataframe(pd.DataFrame({'Motor kamu': pd.Series(masukan)[ANGKA], 'Rata-rata Normal': normal}).round(1),
                     width='stretch')
        laporan = '\n'.join(f'{k}: {v}' for k, v in masukan.items())
        st.download_button('Unduh hasil (.txt)', f'Perkiraan: {hasil}\nSaran: {SARAN[hasil]}\n\n{laporan}', 'diagnosis.txt')

with tab2:
    nama = list(SARAN)
    for i in range(0, len(nama), 3):
        kartu([(n, SARAN[n]) for n in nama[i:i + 3]])
    st.subheader('Sebaran pada dataset')
    st.bar_chart(df['kerusakan'].value_counts(), horizontal=True)

with tab3:
    st.table(pd.DataFrame([
        ('Tegangan aki', 'Volt, diukur dengan multimeter saat mesin mati'),
        ('Suhu mesin', '°C, setelah mesin dipakai'),
        ('RPM idle', 'Putaran mesin saat stasioner'),
        ('Konsumsi BBM', 'Kilometer per liter'),
        ('Km sejak servis', 'Jarak tempuh sejak servis terakhir'),
    ], columns=['Indikator', 'Arti']).set_index('Indikator'))
    st.caption('Nilai wajar berbeda tiap tipe motor. Ikuti buku manual.')

with tab4:
    st.subheader('Perbandingan tiga model')
    tabel = pd.DataFrame(info['metrik']).T
    st.dataframe(tabel.style.format('{:.3f}'), width='stretch')
    st.bar_chart(tabel[['akurasi', 'precision', 'recall', 'f1']], stack=False)
    st.subheader(f'Confusion matrix: {terbaik}')
    st.caption('Baris = sebenarnya, kolom = prediksi.')
    st.dataframe(pd.DataFrame(info['confusion'], index=info['kelas'], columns=info['kelas']), width='stretch')
    kartu([('Recall', 'Dari semua kasus suatu kerusakan, berapa yang berhasil terdeteksi.'),
           ('Precision', 'Dari semua prediksi suatu kerusakan, berapa yang benar.'),
           ('F1', 'Gabungan precision dan recall.')])
    st.subheader('Keterbatasan')
    st.write('Data dibuat secara simulasi, bukan dari bengkel. Model juga menganggap satu motor hanya punya satu kerusakan.')

st.divider()
st.caption(f'Hanya untuk edukasi, bukan pengganti pemeriksaan mekanik. Dibuat oleh {PEMBUAT}')
