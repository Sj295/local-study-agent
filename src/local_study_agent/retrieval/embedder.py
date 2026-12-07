"""Local embedding backends with tokenizer length checking and explicit memory unload."""

from __future__ import annotations

import gc
import hashlib
import re
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from local_study_agent.config import EmbeddingConfig


def _heuristic_token_count(text: str) -> int:
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_chars = len(text) - cjk_chars
    return cjk_chars + max(1, (other_chars + 2) // 3)


class BaseEmbedder(ABC):
    """Abstract local embedding backend."""

    model_id: str
    max_tokens: int

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode document passages into L2-normalized float32 vectors of shape (N, D)."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Encode a single query string into an L2-normalized float32 vector of shape (D,)."""

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count exact (or conservative) tokens for length-guard checks."""

    def unload(self) -> None:
        """Release model weights from memory when idle."""
        return None


class BGEEmbedder(BaseEmbedder):
    """SentenceTransformers wrapper for BAAI/bge-small-zh-v1.5 with lazy load and unload."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self.model_id = config.model_name
        self.max_tokens = config.max_tokens
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self):
        if self._model is None:
            import os
            from pathlib import Path
            from sentence_transformers import SentenceTransformer

            cache_folder = os.getenv("LSA_HF_CACHE")
            local_files_only = False
            if not cache_folder:
                local_cache = Path(".local-runtime/hf_cache")
                if local_cache.exists():
                    cache_folder = str(local_cache.resolve())
                    slug = "models--" + self.config.model_name.replace("/", "--")
                    if (local_cache / slug).exists():
                        local_files_only = True

            self._model = SentenceTransformer(
                self.config.model_name,
                device=self.config.device,
                cache_folder=cache_folder,
                local_files_only=local_files_only,
            )
            self._tokenizer = self._model.tokenizer
        return self._model

    def _ensure_tokenizer(self):
        if self._tokenizer is None:
            self._ensure_loaded()
        return self._tokenizer

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        try:
            tok = self._ensure_tokenizer()
            ids = tok.encode(text, add_special_tokens=True, truncation=False)
            return len(ids)
        except Exception:
            return _heuristic_token_count(text)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        model = self._ensure_loaded()
        vecs = model.encode(
            list(texts),
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        model = self._ensure_loaded()
        prefixed = f"{self.config.query_instruction}{text}" if self.config.query_instruction else text
        vec = model.encode(
            [prefixed],
            batch_size=1,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        return np.asarray(vec, dtype=np.float32)

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            gc.collect()


class HashEmbedder(BaseEmbedder):
    """Deterministic character n-gram hashing embedder for fast offline unit tests."""

    def __init__(self, dim: int = 384, max_tokens: int = 512) -> None:
        self.dim = dim
        self.model_id = f"hash-ngram-{dim}"
        self.max_tokens = max_tokens

    def _featurize(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        norm_text = re.sub(r"\s+", " ", text.lower()).strip()
        if not norm_text:
            return vec

        tokens: list[str] = []
        # Chinese char unigrams and bigrams + ASCII words
        cjk_seq = re.findall(r"[\u4e00-\u9fff]+", norm_text)
        for seg in cjk_seq:
            for ch in seg:
                tokens.append(ch)
            for i in range(len(seg) - 1):
                tokens.append(seg[i : i + 2])
        for word in re.findall(r"[a-z0-9_]+", norm_text):
            tokens.append(word)

        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._featurize(t) for t in texts], axis=0).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._featurize(text)

    def count_tokens(self, text: str) -> int:
        return _heuristic_token_count(text)


def create_embedder(config: EmbeddingConfig) -> BaseEmbedder:
    backend = config.backend.strip().lower()
    if backend == "bge":
        return BGEEmbedder(config)
    if backend == "hash":
        return HashEmbedder(max_tokens=config.max_tokens)
    raise ValueError(f"未知 embedding backend：{config.backend}")
