from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class EmbeddingBackend(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass
class TfidfBackend:
    dimension: int = 256
    seed: int = 42

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_df=1.0,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        matrix = vectorizer.fit_transform(texts)
        max_components = min(matrix.shape[0] - 1, matrix.shape[1] - 1)
        if max_components < 2:
            return normalize(matrix.astype(np.float32)).toarray()
        components = min(self.dimension, max_components)
        reduced = TruncatedSVD(n_components=components, random_state=self.seed).fit_transform(matrix)
        return normalize(reduced.astype(np.float32))


@dataclass
class HFTransformerBackend:
    model_name: str
    device: str = "auto"
    batch_size: int = 32
    pooling: str = "auto"
    cache_dir: str | None = None
    local_files_only: bool = False
    max_length: int = 512

    def _resolve_device(self, torch) -> str:
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "The 'hf-transformer' backend uses the server's existing torch and transformers "
                "installation. Run this command from that configured Python environment; do not "
                "install Torch/CUDA through this project."
            ) from exc

        device = self._resolve_device(torch)
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        )
        model = AutoModel.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        ).to(device)
        model.eval()

        pooling = self.pooling
        if pooling == "auto":
            pooling = "cls" if "bge" in self.model_name.lower() else "mean"

        batches: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                output = model(**encoded).last_hidden_state
                if pooling == "cls":
                    pooled = output[:, 0]
                elif pooling == "mean":
                    mask = encoded["attention_mask"].unsqueeze(-1).to(output.dtype)
                    pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                else:
                    raise ValueError("--pooling must be auto, cls, or mean")
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                batches.append(pooled.detach().cpu().float().numpy())
        return np.vstack(batches)


@dataclass
class SentenceTransformerBackend:
    model_name: str
    device: str = "auto"
    batch_size: int = 32
    cache_dir: str | None = None
    local_files_only: bool = False

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed in this Python environment. Either run "
                "from the server environment where it is already available, or use "
                "--backend hf-transformer, which needs only existing torch + transformers."
            ) from exc
        kwargs = {"device": None if self.device == "auto" else self.device}
        if self.cache_dir:
            kwargs["cache_folder"] = self.cache_dir
        if self.local_files_only:
            kwargs["local_files_only"] = True
        model = SentenceTransformer(self.model_name, **kwargs)
        return np.asarray(
            model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            ),
            dtype=np.float32,
        )


def make_backend(
    name: str,
    *,
    model_name: str,
    device: str,
    batch_size: int,
    dimension: int,
    seed: int,
    pooling: str = "auto",
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> EmbeddingBackend:
    if name == "tfidf":
        return TfidfBackend(dimension=dimension, seed=seed)
    if name == "hf-transformer":
        return HFTransformerBackend(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            pooling=pooling,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    if name == "sentence-transformer":
        return SentenceTransformerBackend(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    raise ValueError(f"Unknown backend: {name}")
