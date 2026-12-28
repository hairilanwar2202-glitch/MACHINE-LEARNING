# Deteksi Kerusakan Motor

Mini project machine learning (CRISP-DM) untuk memperkirakan jenis kerusakan sepeda motor dari gejala dan hasil pengukuran, dengan aplikasi Streamlit.

**Kelas:** Normal, Busi, Aki/Kelistrikan, Sistem Bahan Bakar, CVT, Overheat/Oli

## Isi
- `app.py` : aplikasi Streamlit (4 tab)
- `train_model.py` : latih ulang model
- `metrik.json` : hasil evaluasi
- `.streamlit/config.toml` : tema
- `model_motor.pkl` : model terlatih (Logistic Regression)
- `Deteksi_Kerusakan_Motor.ipynb` : EDA, training, dan evaluasi
- `Data/motor.csv` : dataset **simulasi**
- `requirements.txt` : library

## Hasil (data test)
Akurasi 0,847 dan recall macro 0,853.

## Menjalankan
```
pip install -r requirements.txt
streamlit run app.py
```
Gunakan Python 3.12.

## Keterbatasan
Data dibuat dari aturan yang disederhanakan, bukan dari bengkel. Skor di atas tidak mewakili akurasi di dunia nyata.
