from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every model name, URL, size and threshold comes from env vars (or .env).

    Field `database_url` is read from DATABASE_URL, and so on: pydantic-settings
    matches env vars to field names case-insensitively.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://documind:documind@localhost:5434/documind"
    redis_url: str = "redis://localhost:6380/0"

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "llama3.2:1b"
    llm_max_tokens: int = 512
    llm_temperature: float = 0.1  # low: answers should follow the chunks, not be creative
    llm_timeout_seconds: float = 120.0

    # Empty means "same server as the LLM".
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = 768
    embedding_batch_size: int = 64
    embedding_max_attempts: int = 5
    # nomic-embed-text was trained with these task prefixes; OpenAI models want none.
    embedding_query_prefix: str = "search_query: "
    embedding_document_prefix: str = "search_document: "

    upload_dir: Path = Path("storage/uploads")
    max_upload_mb: int = 50

    # "queue": uploads return 202 and the worker indexes through Redis Streams.
    # "inline": index inside the upload request (tests, single-process demos).
    ingest_mode: Literal["queue", "inline"] = "queue"
    ingest_stream: str = "documind.ingest"      # document.uploaded
    events_stream: str = "documind.events"      # document.indexed / document.failed
    dlq_stream: str = "documind.dlq"
    worker_group: str = "ingestion"
    worker_name: str = ""                       # stable per worker; defaults to hostname
    worker_max_deliveries: int = 3              # then the message goes to the DLQ
    worker_claim_idle_ms: int = 60_000          # reclaim messages pending this long (crashed worker)
    worker_block_ms: int = 5_000
    # Back-pressure: cap embedding requests per second across a worker
    embedding_max_rps: float = 5.0

    # Observability
    otel_exporter: Literal["none", "console", "otlp"] = "none"
    worker_metrics_port: int = 9101
    # US dollars per million tokens, for the cost metric and query log. A local model
    # is free; set these to your provider's prices (e.g. 0.15 / 0.60).
    llm_price_input_per_mtok: float = 0.0
    llm_price_output_per_mtok: float = 0.0
    # Store question text in query_logs. Off by default: only a hash is stored.
    log_question_text: bool = False

    chunk_strategy: str = "structure"
    chunk_size: int = 300
    chunk_overlap: int = 50

    search_candidates: int = 20  # per search system, before fusion and re-ranking
    # How keyword search joins the words of a question: "or" (any word, ranked) or "and"
    # (every word required). Alone, keyword search needs "or": few chunks hold every word
    # of a question (AND: Recall@5 0.35 vs OR: 0.82). Inside hybrid, "and" works better:
    # the keyword list only votes when all terms match, a precise signal that RRF adds
    # to the vector list (MRR 0.837 vs 0.817 with "or").
    keyword_operator: Literal["and", "or"] = "or"
    hybrid_keyword_operator: Literal["and", "or"] = "and"
    hnsw_ef_search: int = 100

    # Cross-encoder re-ranker (ONNX, CPU). Empty disables re-ranking.
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_cache_dir: Path = Path(".cache/fastembed")
    rerank_candidates: int = 20  # how many search results the cross-encoder re-scores
    rerank_cache_size: int = 10_000

    answer_top_k: int = 5
    # Tokens of chunk text allowed in the prompt. Ollama's default context is 4096 tokens
    # for the whole request (system + chunks + question + answer), and it silently drops
    # the start of anything longer, so keep room for the rest.
    context_budget_tokens: int = 2500
    # Refuse without calling the LLM when the best chunk's cosine similarity is below this.
    # Model-specific: with nomic-embed-text, off-topic questions scored 0.49-0.52 and
    # real questions 0.65-0.81 on the kpathsea manual.
    refusal_min_score: float = 0.6

    # LLM-as-judge for evals. Empty means "same as the answering LLM"; a stronger judge
    # than the model being judged gives more trustworthy scores.
    judge_base_url: str = ""
    judge_model: str = ""

    @property
    def embedding_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url

    @property
    def judge_url(self) -> str:
        return self.judge_base_url or self.llm_base_url

    @property
    def judge_model_name(self) -> str:
        return self.judge_model or self.llm_model

    @property
    def embedding_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
