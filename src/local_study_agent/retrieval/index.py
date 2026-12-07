"""Persistent NumPy cosine-similarity vector index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


class VectorIndex:
    """Flat normalized NumPy vector store persisted to disk as .npy + .json."""

    def __init__(self, index_dir: str | Path, *, model_id: str = "") -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.vectors_path = self.index_dir / "vectors.npy"
        self.ids_path = self.index_dir / "chunk_ids.json"
        self.meta_path = self.index_dir / "meta.json"
        self.model_id = model_id
        self.chunk_ids: list[str] = []
        self.vectors: np.ndarray | None = None
        self.load()

    def load(self) -> None:
        if not (self.vectors_path.exists() and self.ids_path.exists()):
            self.chunk_ids = []
            self.vectors = None
            return
        ids = json.loads(self.ids_path.read_text(encoding="utf-8"))
        vecs = np.load(self.vectors_path)
        if vecs.ndim != 2 or len(ids) != vecs.shape[0]:
            raise ValueError(
                f"向量索引文件损坏：chunk_ids 数量({len(ids)})与矩阵行数({vecs.shape})不一致"
            )
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if not self.model_id:
                self.model_id = meta.get("model_id", "")
        self.chunk_ids = list(ids)
        self.vectors = vecs.astype(np.float32, copy=False)

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self.vectors is None or len(self.chunk_ids) == 0:
            arr = np.zeros((0, 1), dtype=np.float32)
        else:
            arr = self.vectors.astype(np.float32, copy=False)
        np.save(self.vectors_path, arr)
        self.ids_path.write_text(
            json.dumps(self.chunk_ids, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        meta = {
            "model_id": self.model_id,
            "count": len(self.chunk_ids),
            "dim": int(arr.shape[1]) if arr.size > 0 else 0,
        }
        self.meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def clear(self) -> None:
        self.chunk_ids = []
        self.vectors = None
        for p in (self.vectors_path, self.ids_path, self.meta_path):
            if p.exists():
                p.unlink()

    def __len__(self) -> int:
        return len(self.chunk_ids)

    @staticmethod
    def _normalize_rows(vecs: np.ndarray) -> np.ndarray:
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return arr / norms

    def add(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        if not chunk_ids:
            return
        norm_vecs = self._normalize_rows(vectors)
        if len(chunk_ids) != norm_vecs.shape[0]:
            raise ValueError("chunk_ids 数量与向量行数不匹配")
        if self.vectors is None or len(self.chunk_ids) == 0:
            self.vectors = norm_vecs
            self.chunk_ids = list(chunk_ids)
        else:
            if self.vectors.shape[1] != norm_vecs.shape[1]:
                raise ValueError(
                    f"向量维度不匹配：索引已有 {self.vectors.shape[1]}，新增 {norm_vecs.shape[1]}"
                )
            self.vectors = np.vstack([self.vectors, norm_vecs])
            self.chunk_ids.extend(chunk_ids)

    def remove_ids(self, remove_set: Iterable[str]) -> int:
        targets = set(remove_set)
        if not targets or self.vectors is None or not self.chunk_ids:
            return 0
        keep_indices = [i for i, cid in enumerate(self.chunk_ids) if cid not in targets]
        removed = len(self.chunk_ids) - len(keep_indices)
        if removed == 0:
            return 0
        if not keep_indices:
            self.chunk_ids = []
            self.vectors = None
        else:
            self.chunk_ids = [self.chunk_ids[i] for i in keep_indices]
            self.vectors = self.vectors[keep_indices]
        self.save()
        return removed

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if self.vectors is None or len(self.chunk_ids) == 0 or top_k <= 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-12:
            q = q / q_norm

        if allowed_chunk_ids is not None:
            mask_indices = [i for i, cid in enumerate(self.chunk_ids) if cid in allowed_chunk_ids]
            if not mask_indices:
                return []
            sub_vecs = self.vectors[mask_indices]
            scores = sub_vecs @ q
            order = np.argsort(-scores)[:top_k]
            return [(self.chunk_ids[mask_indices[int(idx)]], float(scores[int(idx)])) for idx in order]

        scores = self.vectors @ q
        k = min(top_k, len(self.chunk_ids))
        order = np.argsort(-scores)[:k]
        return [(self.chunk_ids[int(idx)], float(scores[int(idx)])) for idx in order]
