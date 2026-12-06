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
- Riwayat chat tersimpan otomatis di browser kamu (per perangkat), jadi tetap ada setelah Chrome ditutup. Hilang kalau data situs dihapus atau pakai mode penyamaran. "Simpan riwayat" tetap bisa dipakai sebagai cadangan.
- Cek parser: `python data_parser.py`
- Kirim foto lewat ikon klip di kolom chat. Groq memakai model qwen/qwen3.8-27b otomatis; OpenAI gpt-4o-mini juga bisa. Untuk Ollama isi model yang mendukung gambar (mis. llava). Foto tidak ikut tersimpan setelah halaman ditutup; teksnya tetap.

## API Key di Streamlit Cloud (tanpa GitHub)
Di halaman app: Manage app -> Settings -> Secrets, tempel:

    GROQ_API_KEY = "gsk_xxx"
    APP_PASSWORD = "password-pilihanmu"   # opsional tapi disarankan

Jangan pernah commit key atau file secrets.toml ke GitHub. Tanpa secret, key tetap bisa diketik di sidebar.
