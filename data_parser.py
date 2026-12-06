"""Membaca lore.txt, membersihkan teks, lalu memecahnya jadi chunks."""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from PIL import Image, ImageOps
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """Rapikan teks mentah."""
    text = text.replace("﻿", "").replace("\r\n", "\n")  # buang BOM & newline Windows
    text = re.sub(r"[ \t]+", " ", text)  # spasi ganda jadi satu
    return re.sub(r"\n{3,}", "\n\n", text).strip()  # maksimal satu baris kosong


def parse_lore(path: str | Path, chunk_size: int = 600, overlap: int = 80) -> list[Document]:
    """Pecah lore per bagian '## Judul', lalu potong bagian yang terlalu panjang."""
    try:
        raw = Path(path).read_text(encoding="utf-8-sig")  # baca file
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"File lore tidak ditemukan: {path}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("lore.txt harus disimpan sebagai UTF-8") from exc

    text = clean_text(raw)
    if not text:
        raise ValueError("lore.txt masih kosong")

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    docs: list[Document] = []
    for section in re.split(r"(?m)^(?=## )", text):  # potong sebelum tiap "## "
        if not section.strip():
            continue
        title = section.splitlines()[0].lstrip("# ").strip()  # judul bagian
        for chunk in splitter.split_text(section):
            # judul diulang supaya potongan lanjutan tidak kehilangan konteks
            body = chunk if chunk.startswith("#") else f"{title}\n{chunk}"
            docs.append(Document(page_content=body, metadata={"section": title}))
    return docs


def character_name(path: str | Path) -> str:
    """Ambil nama dari baris 'Nama: ...' di lore."""
    match = re.search(r"(?mi)^Nama:\s*(.+)$", Path(path).read_text(encoding="utf-8-sig"))
    return match.group(1).strip() if match else "Karakter"


def image_to_data_uri(raw: bytes, max_side: int = 1024) -> str:
    """Perkecil foto dan ubah ke data URI JPEG supaya ringan dikirim ke model."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))  # putar sesuai orientasi HP
    img = img.convert("RGB")  # buang transparansi (PNG/WebP)
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def parse_history(raw: bytes) -> list[dict[str, str]]:
    """Validasi file cadangan chat sebelum dipakai."""
    data = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(data, list) or not all(
        isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
        for m in data
    ):
        raise ValueError("Format file riwayat tidak dikenali")
    return [{"role": m["role"], "content": m["content"]} for m in data]


if __name__ == "__main__":  # self-check: python data_parser.py
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "t.txt"
        sample.write_text("Nama: Uji\r\n\r\n\r\n## Hobi\r\n" + "main   catur. " * 100, encoding="utf-8")
        result = parse_lore(sample)
        assert character_name(sample) == "Uji"
        assert len(result) > 2 and all("  " not in d.page_content for d in result)
        assert result[-1].metadata["section"] == "Hobi" and result[-1].page_content.startswith("Hobi")
    big = io.BytesIO()
    Image.new("RGBA", (3000, 2000), (255, 0, 0, 128)).save(big, "PNG")
    uri = image_to_data_uri(big.getvalue())
    out = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert uri.startswith("data:image/jpeg;base64,") and max(out.size) == 1024
    assert parse_history(b'[{"role":"user","content":"hai","x":1}]') == [{"role": "user", "content": "hai"}]
    for bad in (b"{}", b'[{"role":"system","content":"x"}]', b"bukan json"):
        try:
            parse_history(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("OK")
