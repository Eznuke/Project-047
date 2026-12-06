"""Memori jangka panjang: ChromaDB + RAG."""
from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from data_parser import parse_lore

BASE_DIR = Path(__file__).parent  # folder proyek
LORE_PATH = BASE_DIR / "lore.txt"  # sumber lore
DB_DIR = BASE_DIR / "chroma_db"  # database lokal


class LocalEmbeddings(Embeddings):
    """Embedding gratis bawaan Chroma (MiniLM), jalan di server app tanpa API."""

    def __init__(self) -> None:
        self._fn = DefaultEmbeddingFunction()  # model diunduh sekali saat pertama dipakai

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # shortcut: MiniLM dilatih untuk bahasa Inggris; ganti model multilingual kalau lore besar sering meleset
        return [[float(x) for x in v] for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embeddings(provider: str, api_key: str = "") -> Embeddings:
    """Pilih model embedding sesuai provider."""
    if provider == "Groq":
        return LocalEmbeddings()  # Groq tidak dipakai untuk embedding
    if provider == "OpenAI":
        return OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    return OllamaEmbeddings(model="nomic-embed-text")  # lokal, gratis


def ingest_data(embeddings: Embeddings, provider: str, lore_path: Path = LORE_PATH) -> Chroma:
    """Masukkan lore ke ChromaDB. Lore yang sama tidak di-embed ulang."""
    docs = parse_lore(lore_path)
    # sidik jari isi lore: lore berubah -> koleksi baru
    digest = hashlib.sha256("\0".join(d.page_content for d in docs).encode()).hexdigest()[:16]
    # shortcut: koleksi lama tetap tersimpan; hapus folder chroma_db kalau sudah menumpuk
    store = Chroma(
        collection_name=f"lore_{provider.lower()}_{digest}",
        embedding_function=embeddings,
        persist_directory=str(DB_DIR),
    )
    ids = [f"chunk-{i}" for i in range(len(docs))]  # id tetap, aman diulang
    if len(store.get(ids=ids)["ids"]) < len(ids):  # belum ada / belum lengkap
        store.add_documents(docs, ids=ids)
    return store


def retrieve_memory(store: Chroma, query: str, k: int = 4) -> str:
    """Ambil k potongan lore paling relevan dengan pertanyaan."""
    docs = store.similarity_search(query, k=k)
    return "\n---\n".join(d.page_content for d in docs)
