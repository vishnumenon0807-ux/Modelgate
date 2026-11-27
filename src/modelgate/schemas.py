"""Request bodies."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

# NaN and infinity are refused: they poison drift statistics and some models crash on them.
Finite = Annotated[float, Field(allow_inf_nan=False)]


class PredictRequest(BaseModel):
    instances: list[list[Finite] | dict[str, Finite]] = Field(min_length=1, max_length=1000)
    routing_key: str | None = Field(default=None, max_length=200)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)
    context: list[str] = Field(default_factory=list, max_length=50)
    routing_key: str | None = Field(default=None, max_length=200)
    consistency_samples: int = Field(default=0, ge=0, le=5)


class FeedbackItem(BaseModel):
    request_id: str = Field(max_length=36)
    # the true answer, and/or a reward for A/B tests (1 or 0 for a conversion, or a number such as revenue)
    label: int | Finite | Annotated[str, Field(max_length=200)] | bool | None = None
    reward: Finite | None = None

    @model_validator(mode="after")
    def _something_to_store(self) -> FeedbackItem:
        if self.label is None and self.reward is None:
            raise ValueError("give a label, a reward, or both")
        return self


class FeedbackRequest(BaseModel):
    items: list[FeedbackItem] = Field(min_length=1, max_length=5000)


class PromoteRequest(BaseModel):
    stage: Literal["shadow", "canary", "ab", "production", "staging"]
    # Share of traffic for a canary (default 0.10) or an A/B challenger (default 0.50), or the share of
    # production requests mirrored to a shadow (default 1.0).
    weight: float | None = Field(default=None, gt=0, le=1)
    force: bool = False


class LLMVersionRequest(BaseModel):
    provider: Literal["mock", "openai_compatible"]
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    system_prompt: str | None = None
    temperature: float = Field(default=0.0, ge=0, le=2)
    judge: Literal["lexical", "nli", "llm"] = "lexical"
    description: str = ""
    mock_responses: dict[str, str | list[str]] | None = None
    mock_default: str | None = None


class NoteRequest(BaseModel):
    note: str = Field(max_length=500)


class KeyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9 _.-]+$")
    role: Literal["admin", "deployer", "client", "labeler", "viewer"]
    models: list[str] | None = Field(default=None, max_length=100)
    rate_limit_rps: float | None = Field(default=None, ge=0, le=100_000)
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)


class ExplainRequest(BaseModel):
    instance: list[Finite] | dict[str, Finite]
    # more samples give steadier numbers and cost more model calls
    permutations: int = Field(default=32, ge=4, le=128)
