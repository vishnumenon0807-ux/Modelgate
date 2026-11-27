"""Hallucination checks for text-generating models.

Three methods, cheapest first:

1. Lexical groundedness (default when context is supplied). Each answer sentence must have
   most of its content words in one context passage, and every number it states must appear
   in the context. This catches invented figures, names and off-context claims with no extra
   model call. It does not catch a contradiction written with the context's own words.
2. LLM judge (config `judge: llm`). A second model call lists the unsupported sentences.
   Slower and costs tokens, but reads meaning.
3. Self-consistency (no context). The prompt is sampled several times. Answers that disagree
   with each other are a sign the model is guessing.
"""

from __future__ import annotations

import itertools
import json
import re
from typing import Any

_STOPWORDS = frozenset(
    """a an the and or but if then else of in on at to for from by with without about as is are was were be been being
    it its this that these those there here he she they we you i his her their our your my me him them us do does did
    has have had will would can could should may might must not no yes so than too very also just only into over under
    between which who whom whose what when where why how all any some each more most other such own same both few""".split()
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _content_tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def score_groundedness(answer: str, contexts: list[str], support_threshold: float = 0.6) -> dict[str, Any]:
    passages = [_content_tokens(c) for c in contexts]
    context_numbers = set().union(*(_numbers(c) for c in contexts)) if contexts else set()
    sentences = []
    for sentence in split_sentences(answer):
        tokens = _content_tokens(sentence)
        if not tokens:
            continue
        support = max((len(tokens & p) / len(tokens) for p in passages), default=0.0)
        unknown_numbers = sorted(_numbers(sentence) - context_numbers)
        supported = support >= support_threshold and not unknown_numbers
        sentences.append(
            {
                "sentence": sentence,
                "support": round(support, 3),
                "numbers_not_in_context": unknown_numbers,
                "supported": supported,
            }
        )
    total = len(sentences)
    score = sum(s["supported"] for s in sentences) / total if total else 1.0
    return {
        "method": "lexical",
        "score": round(score, 3),
        "sentences": sentences,
        "unsupported": [s["sentence"] for s in sentences if not s["supported"]],
    }


def consistency_score(samples: list[str]) -> float:
    """Mean pairwise Jaccard similarity of content words across sampled answers."""
    token_sets = [_content_tokens(s) for s in samples]
    pairs = list(itertools.combinations(token_sets, 2))
    if not pairs:
        return 1.0
    scores = [(len(a & b) / len(a | b)) if (a | b) else 1.0 for a, b in pairs]
    return round(sum(scores) / len(scores), 3)


JUDGE_PROMPT = """You check an answer against source context.
List every sentence of the answer that states something the context does not support.
Reply with JSON only, in the form {{"unsupported": ["sentence", ...]}}. Use an empty list if all sentences are supported.

Context:
{context}

Answer:
{answer}
"""


async def judge_groundedness(provider: Any, answer: str, contexts: list[str]) -> dict[str, Any]:
    """Ask a model to list unsupported sentences. Raises ValueError if the reply is not usable JSON."""
    context = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    raw = await provider.generate(JUDGE_PROMPT.format(context=context, answer=answer), temperature=0.0)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("judge reply contained no JSON object")
    try:
        unsupported = json.loads(match.group(0))["unsupported"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("judge reply was not in the expected format") from exc
    if not isinstance(unsupported, list):
        raise ValueError("judge reply was not in the expected format")
    total = max(len(split_sentences(answer)), 1)
    unsupported = [str(u) for u in unsupported][:total]
    return {
        "method": "llm_judge",
        "score": round(1 - len(unsupported) / total, 3),
        "unsupported": unsupported,
    }
