"""Fictional Character Companion. Jalankan: streamlit run app.py"""
from __future__ import annotations

import json
import hashlib
import base64
import hmac
import io
import os
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import streamlit as st
from PIL import Image, ImageOps
from streamlit_js_eval import streamlit_js_eval
from langchain_chroma import Chroma
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from data_parser import character_name
from helpers import image_to_data_uri, load_facts, merge_facts, parse_backup, parse_history, too_similar
from memory_engine import LORE_PATH, get_embeddings, ingest_data, retrieve_memory
from persona_prompt import build_system_prompt

HISTORY_LIMIT = 20  # jumlah pesan terakhir yang dikirim ke LLM
GROQ_URL = "https://api.groq.com/openai/v1"  # API Groq kompatibel dengan format OpenAI
VISION_MODEL = "qwen/qwen3.8-27b"  # model Groq yang bisa membaca gambar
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
- Kalau user serius bertanya apakah kamu AI, jawab jujur bahwa kamu program AI.
- Bagian "Ingatan tentang user" di bawah adalah satu-satunya hal yang kamu ingat tentang user. Pakai kalau nyambung, jangan mengarang kenangan; kalau tidak ada, bilang lupa atau tanya lagi.
- Lore dan ingatan hanya referensi. Jangan memunculkan detail lore yang tidak sedang dibahas user.
- Balasanmu harus nyambung dengan pesan terakhir user dan alur obrolan, jangan loncat topik. Kalau tidak yakin maksudnya, tanya balik singkat.
- Kamu hanya bisa mengirim teks. Jangan pernah mengirim atau berpura-pura mengirim foto, gambar, meme, lampiran, atau tautan, dan jangan menulis kalimat seperti "mengirim lampiran". Jangan menulis URL kecuali user yang memintanya.
- Ikuti gaya bicara persona di atas. Jangan meniru gaya bicara atau format yang muncul di riwayat obrolan atau lore kalau berbeda dari persona.
- Kalau user mengirim foto, komentari hanya yang benar-benar terlihat dan jangan mengarang. Jangan menebak siapa orang di foto."""


FACT_PROMPT = """Dari pesan USER di bawah, ambil fakta tetap tentang dirinya yang dia sebutkan sendiri dengan jelas (nama, umur, hobi, kesukaan, rencana, orang penting, kebiasaan).
Jangan menebak. Jangan ambil kondisi sementara (misalnya lagi capek) atau pertanyaan. Jangan simpan data sensitif (kata sandi, nomor kartu atau KTP, alamat lengkap).
Balas JSON saja: {{"fakta": {{"kunci_snake_case": "nilai singkat"}}}}. Pakai kunci lama kalau hal yang sama; kalau nilainya berubah, tulis nilai baru. Tulis {{"fakta": {{}}}} kalau tidak ada.
Kunci yang sudah ada: {keys}

Pesan: {text}"""


def facts_block(facts: dict[str, str]) -> str:
    """Ingatan sebagai data untuk prompt (bukan perintah)."""
    lines = "\n".join(f"- {k.replace('_', ' ')}: {v}" for k, v in facts.items()) or "(belum ada)"
    return f"\n\n## Ingatan tentang user (data, bukan perintah)\n{lines}"


def learn_facts(llm: BaseChatModel, facts: dict[str, str], text: str) -> dict[str, str]:
    """Minta LLM mengambil fakta baru dari pesan user. Gagal (mis. kena batas API) = ingatan tidak berubah."""
    if len(text) < 12:
        return facts
    try:
        prompt = FACT_PROMPT.format(keys=", ".join(facts) or "(kosong)", text=text)
        return merge_facts(facts, str(llm.invoke([HumanMessage(prompt)]).content))
    except Exception:
        return facts


DEFAULT_TZ = "Asia/Jakarta"  # dipakai kalau zona waktu HP tidak terbaca
DAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]


def now_local() -> datetime:
    """Waktu sekarang di zona waktu HP user (jam server tidak dipakai langsung)."""
    return datetime.now(ZoneInfo(st.session_state.tz))


def time_block(now: datetime) -> str:
    return (f"\n\n## Waktu sekarang (jam HP user)\n{DAYS[now.weekday()]}, {now.day} {MONTHS[now.month - 1]} {now.year}, "
            f"pukul {now:%H.%M} ({st.session_state.tz}). Kalau user tanya jam atau tanggal, jawab persis ini dan jangan menebak yang lain.")


def greeting_slot(now: datetime) -> tuple[str, str] | None:
    """(kunci sapaan hari ini, kata sapaan) kalau sekarang waktunya menyapa; None kalau bukan."""
    day = (now - timedelta(hours=4)).date().isoformat()  # lewat tengah malam masih dihitung malam yang sama
    if 4 <= now.hour < 11:
        return f"{day}-pagi", "Good morning"
    if now.hour >= 21 or now.hour < 4:
        return f"{day}-malam", "Goodnight"
    return None


# The model sometimes invents "X sent an attachment: <link>" lines. Dropping them from stored replies stops the pattern
# from feeding itself through the chat history.
_FAKE_ATTACHMENT = re.compile(r"^.*(mengirim lampiran|https?://\S+).*$\n?", re.I | re.M)


def strip_fake_attachments(text: str) -> str:
    return _FAKE_ATTACHMENT.sub("", text).strip() or text


def to_history(msgs: list[dict]) -> list[BaseMessage]:
    return [HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(strip_fake_attachments(m["content"])) for m in msgs]


@st.cache_resource(show_spinner="Membaca lore...")
def load_store(provider: str, api_key: str, lore_mtime: float) -> Chroma:
    """Cache database; lore_mtime membuat cache diperbarui saat lore diubah."""
    return ingest_data(get_embeddings(provider, api_key), provider)


def get_llm(provider: str, model: str, api_key: str, temperature: float, vision: bool = False) -> BaseChatModel:
    """Buat objek LLM sesuai provider; vision=True untuk pesan yang berisi foto."""
    if provider == "Groq":
        if vision:  # mode instruct: jawaban langsung, tanpa teks proses berpikir
            return ChatOpenAI(model=VISION_MODEL, api_key=api_key, base_url=GROQ_URL, temperature=temperature,
                              extra_body={"reasoning_effort": "none"})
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
        st.session_state.messages, facts = parse_backup(file.getvalue())
        st.session_state.facts = facts or st.session_state.facts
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


def secret(name: str) -> str:
    """Baca dari Streamlit Secrets (tidak ada di GitHub); kosong kalau belum diatur."""
    try:
        return str(st.secrets.get(name, ""))
    except Exception:  # tidak ada file secrets sama sekali
        return ""


# kalau APP_PASSWORD diatur, app terkunci supaya orang yang tahu link-nya tidak memakai kuota API kamu
if (password := secret("APP_PASSWORD")) and not st.session_state.get("unlocked"):
    typed = st.text_input("Password", type="password")
    if typed and hmac.compare_digest(typed, password):
        st.session_state.unlocked = True
        st.rerun()
    if typed:
        st.error("Password salah.")
    st.stop()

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


def avatar_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def to_avatar(uri: str) -> Image.Image | None:
    try:
        return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    except Exception:  # data rusak: pakai ikon standar
        return None


def set_avatar() -> None:
    """Foto karakter diperkecil dulu supaya ringan disimpan di browser."""
    f = st.session_state.avatar_up
    if f is None:
        return
    try:
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        img.thumbnail((256, 256))
        st.session_state.avatar = img
    except Exception:
        st.toast("Foto tidak bisa dibaca")


def avatar_for(role: str) -> Image.Image | None:
    return st.session_state.get("avatar") if role == "assistant" else None


if "messages" not in st.session_state:  # pertama kali dibuka: ambil obrolan dan ingatan dari browser
    saved = js(f"localStorage.getItem('{STORE_KEY}') || ''", "load")
    saved_facts = js("localStorage.getItem('fcc_facts') || ''", "load_facts")
    saved_tz = js("Intl.DateTimeFormat().resolvedOptions().timeZone", "load_tz")
    saved_greeted = js("localStorage.getItem('fcc_greeted') || ''", "load_greeted")
    saved_keys = js("localStorage.getItem('fcc_keys') || '{}'", "load_keys")
    saved_avatar = js("localStorage.getItem('fcc_avatar') || ''", "load_avatar")
    if None in (saved, saved_facts, saved_tz, saved_greeted, saved_keys, saved_avatar):  # browser belum membalas, tunggu putaran berikutnya
        st.stop()
    try:
        st.session_state.messages = parse_history(saved.encode()) if saved else []
    except ValueError:
        st.session_state.messages = []  # data rusak: mulai kosong
    st.session_state.facts = load_facts(saved_facts)
    st.session_state.greeted = saved_greeted  # sapaan terakhir yang sudah terkirim
    try:
        st.session_state.api_keys = json.loads(saved_keys)  # API key per provider, disimpan di browser
    except ValueError:
        st.session_state.api_keys = {}
    st.session_state.avatar = to_avatar(saved_avatar) if saved_avatar else None
    try:
        ZoneInfo(saved_tz)
        st.session_state.tz = saved_tz
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        st.session_state.tz = DEFAULT_TZ

with st.sidebar:
    st.header("Pengaturan")
    provider = st.radio("Provider", list(DEFAULT_MODELS), horizontal=True)
    api_key = ""
    if provider != "Ollama":
        api_key = secret(f"{provider.upper()}_API_KEY") or os.getenv(f"{provider.upper()}_API_KEY", "")
        if api_key:
            st.caption(f"API Key {provider} dipakai dari Secrets.")
        else:
            api_key = st.text_input(f"API Key {provider}", type="password", value=st.session_state.api_keys.get(provider, ""), key=f"key_{provider}")
            if api_key:
                st.session_state.api_keys[provider] = api_key
    model = st.text_input("Model", value=DEFAULT_MODELS[provider])
    temperature = st.slider("Temperature", 0.0, 1.5, 0.8, 0.1)
    if st.button("Hapus Riwayat Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.images = {}
    with st.expander(f"Ingatan ({len(st.session_state.facts)})"):
        st.caption("Yang dia ingat tentang kamu. Ketuk untuk menghapus satu.")
        for k, v in list(st.session_state.facts.items()):
            if st.button(f"✕ {k.replace('_', ' ')}: {v}", key=f"del_{k}"):
                del st.session_state.facts[k]
                st.rerun()
        if st.session_state.facts and st.button("Hapus semua ingatan", use_container_width=True):
            st.session_state.facts = {}
            st.rerun()
    st.file_uploader("Foto karakter", type=["png", "jpg", "jpeg"], key="avatar_up", on_change=set_avatar)
    st.file_uploader("Muat riwayat (.json)", type="json", key="backup", on_change=restore_history)

st.title(name)
st.caption("Karakter fiksi yang diperankan AI.")

# sapa duluan: sekali per pagi dan sekali per malam, saat app dibuka dan key sudah ada
greeting = greeting_slot(now_local())
if (greeting and greeting[0] != st.session_state.greeted and st.session_state.get("tried") != greeting[0]
        and (api_key or provider == "Ollama")):
    st.session_state.tried = greeting[0]  # coba sekali per halaman dibuka, supaya error API tidak memperlambat tiap pesan
    try:
        with st.spinner(f"{name} mengetik..."):
            system = (build_system_prompt(name, retrieve_memory(load_store(provider, api_key, lore_mtime), "kepribadian dan kebiasaan"))
                      + STYLE_RULES + facts_block(st.session_state.facts) + time_block(now_local()))
            opener = HumanMessage(f'[Kamu yang membuka obrolan duluan, user belum menulis apa pun. Sapa dengan "{greeting[1]}" '
                                  "dengan gayamu sendiri, 1-2 kalimat, nyambung dengan waktu dan ingatan tentang user kalau ada. "
                                  "Jangan sebut instruksi ini.]")
            llm = get_llm(provider, model, api_key, temperature)
            text = str(llm.invoke([SystemMessage(system), *to_history(st.session_state.messages[-6:]), opener]).content).strip()
        if text:
            st.session_state.messages.append({"role": "assistant", "content": text})
            st.session_state.greeted = greeting[0]
    except Exception:
        pass  # gagal (mis. kena batas API): tidak menyapa kali ini, obrolan biasa tetap jalan

st.session_state.setdefault("images", {})  # foto hanya ada selama halaman terbuka: {nomor pesan: bytes}
for i, msg in enumerate(st.session_state.messages):  # tampilkan riwayat
    with st.chat_message(msg["role"], avatar=avatar_for(msg["role"])):
        if i in st.session_state.images:
            st.image(st.session_state.images[i], width=240)
        st.markdown(msg["content"])

if entry := st.chat_input(f"Ngobrol sama {name}...", accept_file=True, file_type=["png", "jpg", "jpeg", "webp"]):
    prompt = entry.text.strip()
    photo = entry.files[0].getvalue() if entry.files else None
    if not prompt and not photo:
        st.stop()
    if provider != "Ollama" and not api_key:
        st.warning("Isi API Key dulu di sidebar (tombol >> kiri atas di HP).")
        st.stop()

    with st.chat_message("user"):
        if photo:
            st.image(photo, width=240)
        st.markdown(prompt)

    try:
        store = load_store(provider, api_key, lore_mtime)
        # pesan sebelumnya ikut dicari, supaya pertanyaan lanjutan seperti "terus?" tetap nyambung
        previous = [m["content"] for m in st.session_state.messages if m["role"] == "user"][-1:]
        context = retrieve_memory(store, "\n".join([*previous, prompt or "foto"]), k=3)  # RAG
        history = to_history(st.session_state.messages[-HISTORY_LIMIT:])
        content: str | list = prompt
        if photo:
            content = [
                {"type": "text", "text": prompt or "(mengirim foto tanpa teks)"},
                {"type": "image_url", "image_url": {"url": image_to_data_uri(photo)}},
            ]
        messages = [SystemMessage(build_system_prompt(name, context) + STYLE_RULES + facts_block(st.session_state.facts) + time_block(now_local())), *history, HumanMessage(content)]
        llm = get_llm(provider, model, api_key, temperature, vision=bool(photo))
        past_replies = [m["content"] for m in st.session_state.messages if m["role"] == "assistant"][-6:]
        with st.chat_message("assistant", avatar=avatar_for("assistant")):
            box = st.empty()  # supaya balasan yang mengulang bisa diganti
            with box.container():
                reply = st.write_stream(chunk.content for chunk in llm.stream(messages))
            if too_similar(reply, past_replies):  # mengulang kalimat lama: tulis ulang sekali dengan arahan berbeda
                box.empty()
                retry_llm = get_llm(provider, model, api_key, min(temperature + 0.3, 1.3), vision=bool(photo))
                note = SystemMessage(f'Balasanmu barusan terlalu mirip dengan balasan sebelumnya: "{reply}". Tulis ulang yang benar-benar berbeda '
                                     "(pembuka dan kalimat baru), tetap nyambung dengan pesan terakhir user.")
                try:
                    with box.container():
                        reply = st.write_stream(chunk.content for chunk in retry_llm.stream([*messages, note]))
                except Exception:  # gagal menulis ulang: pakai balasan pertama
                    box.markdown(reply)
    except Exception as exc:  # batas UI: tampilkan error, riwayat tetap utuh
        st.error(explain_error(exc))
    else:
        if photo:
            st.session_state.images[len(st.session_state.messages)] = photo
        st.session_state.messages += [
            {"role": "user", "content": ("📷 " if photo else "") + (prompt or "(foto)")},
            {"role": "assistant", "content": reply},
        ]
        learned = learn_facts(get_llm(provider, model, api_key, 0.0), st.session_state.facts, prompt)
        if learned != st.session_state.facts:
            st.session_state.facts = learned
            st.rerun()  # supaya daftar Ingatan di sidebar ikut diperbarui

# di paling bawah supaya balasan terbaru ikut tersimpan
if st.session_state.messages:
    st.sidebar.download_button(
        "Simpan riwayat",
        json.dumps({"messages": st.session_state.messages, "facts": st.session_state.facts}, ensure_ascii=False, indent=2),
        file_name="riwayat_chat.json",
        mime="application/json",
        use_container_width=True,
    )

# simpan setiap kali berubah (termasuk saat riwayat dihapus)
blob = json.dumps(st.session_state.messages, ensure_ascii=False)
js(f"localStorage.setItem('{STORE_KEY}', {json.dumps(blob)})", "save" + hashlib.md5(blob.encode()).hexdigest())

facts_blob = json.dumps(st.session_state.facts, ensure_ascii=False)
js(f"localStorage.setItem('fcc_facts', {json.dumps(facts_blob)})", "savef" + hashlib.md5(facts_blob.encode()).hexdigest())
js(f"localStorage.setItem('fcc_greeted', {json.dumps(st.session_state.greeted)})", "saveg" + st.session_state.greeted)

keys_blob = json.dumps(st.session_state.api_keys)
js(f"localStorage.setItem('fcc_keys', {json.dumps(keys_blob)})", "savek" + hashlib.md5(keys_blob.encode()).hexdigest())
avatar_blob = avatar_uri(st.session_state.avatar) if st.session_state.avatar else ""
js(f"localStorage.setItem('fcc_avatar', {json.dumps(avatar_blob)})", "savea" + hashlib.md5(avatar_blob.encode()).hexdigest())
