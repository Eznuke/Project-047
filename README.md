# Fictional Character Companion

## 1. Install (Python 3.10+)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## 2. Siapkan lore
Edit `lore.txt` (UTF-8). Baris `Nama: ...` menentukan nama karakter, tiap topik diawali `## Judul`.
Sifat dan contoh dialog ada di `persona_prompt.py`; ubah juga kalau karakternya bukan tsundere.
Isi hanya dengan karakter fiksi.

## 3. Jalankan
    streamlit run app.py
- Groq (paket gratis): buat key di https://console.groq.com/keys, tempel di sidebar.
- OpenAI (berbayar): masukkan API Key di sidebar.
- Ollama (lokal): `ollama pull llama3.1` dan `ollama pull nomic-embed-text`, lalu pilih "Ollama".

## Buka dari HP
Jalankan di laptop, lalu buka "Network URL" yang muncul di terminal (HP dan laptop satu WiFi).

## Catatan
- Riwayat chat hilang kalau halaman di-refresh. Pakai "Simpan riwayat" dulu, lalu muat lagi lewat sidebar.
- Cek parser: `python data_parser.py`
