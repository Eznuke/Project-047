"""Fictional Character Companion. Jalankan: streamlit run app.py"""
from __future__ import annotations

import json
import hashlib
import os

import streamlit as st
from streamlit_js_eval import streamlit_js_eval
from langchain_chroma import Chroma
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from data_parser import character_name, parse_history
from memory_engine import LORE_PATH, get_embeddings, ingest_data, retrieve_memory
from persona_prompt import build_system_prompt

HISTORY_LIMIT = 20  # jumlah pesan terakhir yang dikirim ke LLM
GROQ_URL = "https://api.groq.com/openai/v1"  # API Groq kompatibel dengan format OpenAI
DEFAULT_MODELS = {"Groq": "openai/gpt-oss-120b", "OpenAI": "gpt-4o-mini", "Ollama": "llama3.1"}

# ditempel setelah persona, jadi berlaku untuk persona apa pun
STYLE_RULES = """

## Cara membalas
- Tanggapi dulu isi pesan terakhir user, secara spesifik.
- Sebelum menjawab, lihat balasanmu sebelumnya. Jangan ulangi kalimat, pembuka, penutup, atau pertanyaan yang sama.
- Pertanyaan perhatian (sudah makan, sudah tidur, lagi apa) hanya kalau topiknya pas, maksimal sekali per obrolan.
- Tidak perlu selalu menutup balasan dengan pertanyaan.
- Contoh dialog di persona hanya menunjukkan nada. Jangan salin kalimatnya.
- Emoji opsional: 0 sampai 2 per balasan, di akhir kalimat, sesuai emosinya, dan jangan sama terus.
- Pakai emoji asli, bukan teks seperti :) atau :senyum: atau (emoji sedih).
- Kalau user serius bertanya apakah kamu AI, jawab jujur bahwa kamu program AI."""


@st.cache_resource(show_spinner="Membaca lore...")
def load_store(provider: str, api_key: str, lore_mtime: float) -> Chroma:
    """Cache database; lore_mtime membuat cache diperbarui saat lore diubah."""
    return ingest_data(get_embeddings(provider, api_key), provider)


def get_llm(provider: str, model: str, api_key: str, temperature: float) -> BaseChatModel:
    """Buat objek LLM sesuai provider."""
    if provider == "Groq":
        return ChatOpenAI(model=model, api_key=api_key, base_url=GROQ_URL, temperature=temperature)
    if provider == "OpenAI":
        return ChatOpenAI(model=model, api_key=api_key, temperature=temperature)
    return ChatOllama(model=model, temperature=temperature)


def restore_history() -> None:
    """Muat cadangan chat yang diunggah."""
    file = st.session_state.backup
    if file is None:
        return
    try:
        st.session_state.messages = parse_history(file.getvalue())
    except ValueError as exc:
        st.toast(f"Gagal memuat riwayat: {exc}")


def explain_error(exc: Exception) -> str:
    """Terjemahkan error API yang paling sering muncul."""
    hints = {
        401: "API Key salah atau sudah tidak berlaku.",
        404: "Model tidak ditemukan. Ganti nama di kolom Model.",
        429: "Kena batas pemakaian. Tunggu sebentar lalu kirim lagi.",
    }
    return hints.get(getattr(exc, "status_code", None), f"Gagal membalas: {exc}")


st.set_page_config(page_title="Fictional Character Companion", page_icon="💬")

try:
    name = character_name(LORE_PATH)  # nama dari lore.txt
    lore_mtime = LORE_PATH.stat().st_mtime  # waktu lore terakhir diubah
except (OSError, UnicodeDecodeError) as exc:
    st.error(f"Gagal membaca lore.txt: {exc}")
    st.stop()

STORE_KEY = "fcc_history"  # nama penyimpanan di browser


def js(code: str, key: str):
    """Jalankan JavaScript di browser; error penyimpanan (mode privat) tidak boleh mematikan app."""
    return streamlit_js_eval(js_expressions=f"(()=>{{try{{return {code}}}catch(e){{return ''}}}})()", key=key)


if "messages" not in st.session_state:  # pertama kali dibuka: ambil obrolan dari browser
    saved = js(f"localStorage.getItem('{STORE_KEY}') || ''", "load")
    if saved is None:  # browser belum membalas, tunggu putaran berikutnya
        st.stop()
    try:
        st.session_state.messages = parse_history(saved.encode()) if saved else []
    except ValueError:
        st.session_state.messages = []  # data rusak: mulai kosong

with st.sidebar:
    st.header("Pengaturan")
    provider = st.radio("Provider", list(DEFAULT_MODELS), horizontal=True)
    api_key = ""
    if provider != "Ollama":
        env_key = os.getenv(f"{provider.upper()}_API_KEY", "")
        api_key = st.text_input(f"API Key {provider}", value=env_key, type="password")
    model = st.text_input("Model", value=DEFAULT_MODELS[provider])
    temperature = st.slider("Temperature", 0.0, 1.5, 0.8, 0.1)
    if st.button("Hapus Riwayat Chat", use_container_width=True):
        st.session_state.messages = []
    st.file_uploader("Muat riwayat (.json)", type="json", key="backup", on_change=restore_history)

st.title(name)
st.caption("Karakter fiksi yang diperankan AI.")

for msg in st.session_state.messages:  # tampilkan riwayat
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input(f"Ngobrol sama {name}..."):
    if provider != "Ollama" and not api_key:
        st.warning("Isi API Key dulu di sidebar (tombol >> kiri atas di HP).")
        st.stop()

    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        store = load_store(provider, api_key, lore_mtime)
        # pesan sebelumnya ikut dicari, supaya pertanyaan lanjutan seperti "terus?" tetap nyambung
        previous = [m["content"] for m in st.session_state.messages if m["role"] == "user"][-1:]
        context = retrieve_memory(store, "\n".join([*previous, prompt]))  # RAG
        history: list[BaseMessage] = [
            HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
            for m in st.session_state.messages[-HISTORY_LIMIT:]
        ]
        messages = [SystemMessage(build_system_prompt(name, context) + STYLE_RULES), *history, HumanMessage(prompt)]
        llm = get_llm(provider, model, api_key, temperature)
        with st.chat_message("assistant"):
            reply = st.write_stream(chunk.content for chunk in llm.stream(messages))
    except Exception as exc:  # batas UI: tampilkan error, riwayat tetap utuh
        st.error(explain_error(exc))
    else:
        st.session_state.messages += [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": reply},
        ]

# di paling bawah supaya balasan terbaru ikut tersimpan
if st.session_state.messages:
    st.sidebar.download_button(
        "Simpan riwayat",
        json.dumps(st.session_state.messages, ensure_ascii=False, indent=2),
        file_name="riwayat_chat.json",
        mime="application/json",
        use_container_width=True,
    )

# simpan setiap kali berubah (termasuk saat riwayat dihapus)
blob = json.dumps(st.session_state.messages, ensure_ascii=False)
js(f"localStorage.setItem('{STORE_KEY}', {json.dumps(blob)})", "save" + hashlib.md5(blob.encode()).hexdigest())
