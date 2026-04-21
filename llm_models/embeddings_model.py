import os
from pathlib import Path
from typing import List

from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


class LocalBGEEmbeddings(Embeddings):
    """Use a local BGE embedding model from Hugging Face."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str | None = None,
        normalize_embeddings: bool = True,
    ):
        project_root = Path(__file__).resolve().parents[3]
        cache_dir = project_root / ".cache" / "huggingface"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_dir / "hub"))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir / "transformers"))

        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings

        model_kwargs = {"trust_remote_code": True}
        if device:
            model_kwargs["device"] = device

        self.model = SentenceTransformer(model_name, cache_folder=str(cache_dir), **model_kwargs)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        cleaned_texts = [text if isinstance(text, str) else str(text) for text in texts]
        embeddings = self.model.encode(
            cleaned_texts,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


openai_embedding = LocalBGEEmbeddings()
bge_embedding = openai_embedding


if __name__ == "__main__":
    print(f"model={bge_embedding.model_name}")
    result = bge_embedding.embed_query("测试一下 embedding 是否可用")
    print(f"embedding_dim={len(result)}")
    print(result[:8])
