from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Centralized runtime settings for the TrustGraph verification engine."""

    app_name: str = "TrustGraph Multi-Agent Verification Engine"
    version: str = "2.0.0"
    environment: str = os.getenv("TRUSTGRAPH_ENV", "development")
    log_level: str = os.getenv("TRUSTGRAPH_LOG_LEVEL", "INFO")

    # Pluggable LLM provider settings (auto-falls back to local analytical engine)
    llm_provider: str = os.getenv("TRUSTGRAPH_LLM_PROVIDER", "auto")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    generator_model: str = os.getenv("TRUSTGRAPH_GENERATOR_MODEL", "gpt-4o-mini")
    judge_model: str = os.getenv("TRUSTGRAPH_JUDGE_MODEL", "gpt-4o")
    llm_timeout_s: float = float(os.getenv("TRUSTGRAPH_LLM_TIMEOUT_S", "25.0"))
    llm_max_retries: int = int(os.getenv("TRUSTGRAPH_LLM_MAX_RETRIES", "2"))

    # Hybrid RAG + Reranking settings
    embedding_dim: int = int(os.getenv("TRUSTGRAPH_EMBEDDING_DIM", "384"))
    rrf_k: int = int(os.getenv("TRUSTGRAPH_RRF_K", "60"))
    mmr_lambda: float = float(os.getenv("TRUSTGRAPH_MMR_LAMBDA", "0.75"))
    top_k_evidence: int = int(os.getenv("TRUSTGRAPH_TOP_K", "5"))
    chunk_size_words: int = int(os.getenv("TRUSTGRAPH_CHUNK_WORDS", "75"))
    chunk_overlap_words: int = int(os.getenv("TRUSTGRAPH_CHUNK_OVERLAP", "15"))

    # Multi-agent verification & reflection settings
    max_reflection_rounds: int = int(os.getenv("TRUSTGRAPH_MAX_REFLECTIONS", "2"))
    min_confidence_to_exit: float = float(os.getenv("TRUSTGRAPH_MIN_CONFIDENCE", "0.76"))
    early_exit_confidence: float = float(os.getenv("TRUSTGRAPH_EARLY_EXIT_CONF", "0.86"))
    semantic_cache_threshold: float = float(os.getenv("TRUSTGRAPH_CACHE_SIM", "0.94"))
    semantic_cache_ttl_s: int = int(os.getenv("TRUSTGRAPH_CACHE_TTL_S", "300"))
    max_parallel_workers: int = int(os.getenv("TRUSTGRAPH_MAX_WORKERS", "6"))

    # A/B testing & SQLite storage
    treatment_rollout_ratio: float = float(os.getenv("TRUSTGRAPH_TREATMENT_RATIO", "0.50"))
    sqlite_db_path: str = os.getenv("TRUSTGRAPH_DB_PATH", ":memory:")


settings = Settings()
