from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["fixed", "structure"] = "structure"
    size: int = 300
    overlap: int = 50


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["vector", "keyword", "hybrid"] = "vector"
    top_k: int = 5
    rerank: bool = False


class EvalConfig(BaseModel):
    """One experiment. Change one field between two configs to learn what that field does."""

    model_config = ConfigDict(extra="forbid")
    name: str
    description: str = ""
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    answers: bool = True  # False: retrieval metrics only, no LLM calls (fast)


def load_config(path: Path) -> EvalConfig:
    return EvalConfig.model_validate(yaml.safe_load(path.read_text()))
