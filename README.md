# klasifikasi-bank-customer-churn

## Menjalankan aplikasi

1. Latih model dari dataset bank:

   ```bash
   python train.py
   ```

2. Jalankan aplikasi dan API dengan Docker Compose:

   ```bash
   docker compose up --build
   ```

Streamlit tersedia di `http://localhost:8501` dan API di `http://localhost:8000`.
