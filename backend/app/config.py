from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for TrustGraph verification services."""

    environment: str = os.getenv("TRUSTGRAPH_ENV", "development")
    llm_model: str = os.getenv("TRUSTGRAPH_LLM_MODEL", "gpt-4o-mini")
    judge_model: str = os.getenv("TRUSTGRAPH_JUDGE_MODEL", "gpt-4o")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")

    # Hybrid RAG hyperparameters
    embedding_dim: int = int(os.getenv("TRUSTGRAPH_EMBEDDING_DIM", "256"))
    rrf_k: int = int(os.getenv("TRUSTGRAPH_RRF_K", "60"))
    top_k_evidence: int = int(os.getenv("TRUSTGRAPH_TOP_K", "5"))
    chunk_size_words: int = int(os.getenv("TRUSTGRAPH_CHUNK_WORDS", "80"))
    chunk_overlap_words: int = int(os.getenv("TRUSTGRAPH_CHUNK_OVERLAP", "16"))

    # Self-reflection and Responsible AI judge thresholds
    max_reflection_rounds: int = int(os.getenv("TRUSTGRAPH_MAX_REFLECTIONS", "2"))
    min_confidence_to_exit: float = float(os.getenv("TRUSTGRAPH_MIN_CONFIDENCE", "0.78"))
    early_exit_confidence: float = float(os.getenv("TRUSTGRAPH_EARLY_EXIT_CONF", "0.88"))
    treatment_rollout_ratio: float = float(os.getenv("TRUSTGRAPH_TREATMENT_RATIO", "0.50"))


settings = Settings()
