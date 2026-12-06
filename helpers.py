"""Fungsi bantu app.py: foto, ingatan fakta, dan cadangan riwayat chat."""
from __future__ import annotations

import base64
import io
import json
import re
from difflib import SequenceMatcher

from PIL import Image, ImageOps


def image_to_data_uri(raw: bytes, max_side: int = 1024) -> str:
    """Perkecil foto dan ubah ke data URI JPEG supaya ringan dikirim ke model."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))  # putar sesuai orientasi HP
    img = img.convert("RGB")  # buang transparansi (PNG/WebP)
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def load_facts(raw: str) -> dict[str, str]:
    """Baca ingatan yang tersimpan di browser; data rusak jadi kosong."""
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def merge_facts(facts: dict[str, str], raw: str, limit: int = 40, per_message: int = 5) -> dict[str, str]:
    """Gabungkan fakta baru dari jawaban LLM ke ingatan lama. Jawaban tidak valid diabaikan."""
    match = re.search(r"\{.*\}", raw, re.S)  # JSON bisa terbungkus teks atau ```
    if not match:
        return facts
    try:
        found = json.loads(match.group()).get("fakta", {})
    except ValueError:
        return facts
    if not isinstance(found, dict):
        return facts
    merged = dict(facts)
    for key, value in list(found.items())[:per_message]:
        key = re.sub(r"[^a-z0-9_]+", "_", str(key).lower()).strip("_")[:40]
        value = str(value).strip()[:120]
        if key and value:
            merged.pop(key, None)  # dipindah ke akhir: yang paling baru dipertahankan saat melebihi batas
            merged[key] = value
    return dict(list(merged.items())[-limit:])


def parse_history(raw: bytes) -> list[dict[str, str]]:
    """Validasi file cadangan chat sebelum dipakai."""
    data = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(data, list) or not all(
        isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
        for m in data
    ):
        raise ValueError("Format file riwayat tidak dikenali")
    return [{"role": m["role"], "content": m["content"]} for m in data]


def parse_backup(raw: bytes) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Cadangan baru berisi riwayat dan ingatan; cadangan lama (daftar pesan saja) tetap bisa dimuat."""
    data = json.loads(raw.decode("utf-8-sig"))
    if isinstance(data, dict):
        return parse_history(json.dumps(data.get("messages", [])).encode()), load_facts(json.dumps(data.get("facts", {})))
    return parse_history(raw), {}


def _sentences(text: str) -> list[str]:
    """Kalimat dinormalisasi (tanpa emoji dan tanda baca); kalimat di bawah 4 kata dilewati."""
    parts = (" ".join(re.sub(r"[^\w\s]|_", "", p.lower()).split()) for p in re.split(r"[.!?…\n]+", text))
    return [s for s in parts if len(s.split()) >= 4]


def too_similar(reply: str, previous: list[str], threshold: float = 0.7) -> bool:
    """True kalau balasan mengulang kalimat atau hampir sama dengan salah satu balasan sebelumnya."""
    mine = _sentences(reply)
    if not mine:
        return False  # balasan sangat pendek ("iya", "hmm") wajar sama
    for old_text in previous:
        old = _sentences(old_text)
        if any(SequenceMatcher(None, a, b).ratio() >= 0.9 for a in mine for b in old):
            return True
        if old and SequenceMatcher(None, " ".join(mine), " ".join(old)).ratio() >= threshold:
            return True
    return False


if __name__ == "__main__":  # self-check: python helpers.py
    big = io.BytesIO()
    Image.new("RGBA", (3000, 2000), (255, 0, 0, 128)).save(big, "PNG")
    uri = image_to_data_uri(big.getvalue())
    out = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert uri.startswith("data:image/jpeg;base64,") and max(out.size) == 1024
    assert load_facts("bukan json") == {} and load_facts('{"a": 1}') == {"a": "1"} and load_facts("[1]") == {}
    old = {"nama": "Asa", "game": "Hades"}
    assert merge_facts(old, 'ok ```json\n{"fakta": {"Game": "Elden Ring"}}```') == {"nama": "Asa", "game": "Elden Ring"}
    assert merge_facts(old, "rusak") == old and merge_facts(old, '{"fakta": [1]}') == old and merge_facts(old, "{}") == old
    assert list(merge_facts({f"k{i}": "v" for i in range(40)}, '{"fakta": {"baru": "x"}}')) [-1] == "baru"
    assert len(merge_facts({f"k{i}": "v" for i in range(40)}, '{"fakta": {"baru": "x"}}')) == 40
    assert parse_history(b'[{"role":"user","content":"hai","x":1}]') == [{"role": "user", "content": "hai"}]
    for bad in (b"{}", b'[{"role":"system","content":"x"}]', b"bukan json"):
        try:
            parse_history(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert parse_backup(b'{"messages":[{"role":"user","content":"hai"}],"facts":{"game":"Hades"}}') == ([{"role": "user", "content": "hai"}], {"game": "Hades"})
    assert parse_backup(b'[{"role":"user","content":"x"}]') == ([{"role": "user", "content": "x"}], {})
    assert too_similar("Udah makan belum? Aku nungguin kamu dari tadi lho", ["Hai! udah makan belum? Aku nungguin kamu dari tadi lho 🥺"])
    assert too_similar("Aku capek banget hari ini sumpah", ["Aku capek banget hari ini sumpah deh"])
    assert not too_similar("Wah seru banget ceritanya, terus gimana?", ["Udah makan belum? Aku nungguin kamu"])
    assert not too_similar("iya", ["iya"]) and not too_similar("hmm ok", []) and not too_similar("Halo juga kamu", [])
    print("OK")
