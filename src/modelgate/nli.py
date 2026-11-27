"""Hallucination check with a natural language inference (NLI) model.

An NLI model reads a premise and a hypothesis and says whether the premise entails the
hypothesis, contradicts it, or neither. Here the context passages are premises and each
sentence of the answer is a hypothesis. This sits between the two other checks:

- the lexical check is free but only compares words, so "does not cover" passes for "covers"
- the LLM judge reads meaning but costs a second model call
- the NLI check reads meaning with a small local model, in milliseconds, at no cost per call

The model is loaded from MODELGATE_NLI_MODEL_DIR, which must hold:
  model.onnx      a sequence-pair classifier exported to ONNX
  tokenizer.json  its Hugging Face tokenizer
  config.json     with id2label naming the entailment and contradiction classes
`scripts/fetch_nli_model.py` downloads one.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .monitoring.groundedness import _numbers, split_sentences
from .onnx_backend import _quiet


class NliUnavailable(Exception):
    pass


class NliChecker:
    def __init__(
        self,
        model_dir: str | Path,
        entailment_threshold: float = 0.5,
        contradiction_threshold: float = 0.5,
        max_length: int = 256,
        threads: int = 1,
    ) -> None:
        import onnxruntime as ort

        _quiet(ort)

        directory = Path(model_dir)
        missing = [
            f for f in ("model.onnx", "tokenizer.json", "config.json") if not (directory / f).is_file()
        ]
        if missing:
            raise NliUnavailable(f"{directory} is missing {missing}")
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise NliUnavailable("the NLI check needs the 'tokenizers' package") from exc

        labels = {
            int(k): str(v).lower()
            for k, v in json.loads((directory / "config.json").read_text())["id2label"].items()
        }
        self._entail = next((i for i, name in labels.items() if "entail" in name), None)
        self._contra = next((i for i, name in labels.items() if "contra" in name), None)
        if self._entail is None or self._contra is None:
            raise NliUnavailable(
                f"config.json id2label must name entailment and contradiction classes, got {labels}"
            )

        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_length)
        if self._tokenizer.padding is None:
            self._tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        self._session = ort.InferenceSession(
            str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._entail_threshold = entailment_threshold
        self._contra_threshold = contradiction_threshold
        self._lock = threading.Lock()  # the tokenizer's padding state is shared
        self.name = directory.name

    def _probabilities(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        with self._lock:
            encoded = self._tokenizer.encode_batch(pairs)
        feed = {"input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64)}
        if "attention_mask" in self._inputs:
            feed["attention_mask"] = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.asarray([e.type_ids for e in encoded], dtype=np.int64)
        logits = np.asarray(self._session.run(None, feed)[0], dtype=float)
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)

    @staticmethod
    def _premises(contexts: list[str], window: int = 3, long_passage_words: int = 120) -> list[str]:
        """Short passages are used whole. Long ones are cut into overlapping runs of sentences."""
        premises: list[str] = []
        for passage in contexts:
            if len(passage.split()) <= long_passage_words:
                premises.append(passage)
                continue
            sentences = split_sentences(passage)
            for start in range(0, len(sentences), window - 1):
                premises.append(" ".join(sentences[start : start + window]))
        return premises[:40]

    def check(self, answer: str, contexts: list[str]) -> dict[str, Any]:
        premises = self._premises(contexts)
        hypotheses = split_sentences(answer)[:25]
        if not premises or not hypotheses:
            return {
                "method": "nli",
                "model": self.name,
                "score": 1.0,
                "sentences": [],
                "unsupported": [],
                "contradicted": [],
            }
        pairs = [(premise, hypothesis) for hypothesis in hypotheses for premise in premises]
        probabilities = self._probabilities(pairs).reshape(len(hypotheses), len(premises), -1)
        context_numbers = set().union(*(_numbers(c) for c in contexts))

        sentences = []
        for sentence, per_premise in zip(hypotheses, probabilities):
            entailment = float(per_premise[:, self._entail].max())
            contradiction = float(per_premise[:, self._contra].max())
            unknown_numbers = sorted(_numbers(sentence) - context_numbers)
            if contradiction >= self._contra_threshold and contradiction > entailment:
                verdict = "contradicted"
            elif entailment >= self._entail_threshold and not unknown_numbers:
                verdict = "supported"
            else:
                verdict = "unsupported"
            sentences.append(
                {
                    "sentence": sentence,
                    "entailment": round(entailment, 3),
                    "contradiction": round(contradiction, 3),
                    "numbers_not_in_context": unknown_numbers,
                    "verdict": verdict,
                }
            )
        supported = sum(1 for s in sentences if s["verdict"] == "supported")
        return {
            "method": "nli",
            "model": self.name,
            "score": round(supported / len(sentences), 3),
            "sentences": sentences,
            "unsupported": [s["sentence"] for s in sentences if s["verdict"] != "supported"],
            "contradicted": [s["sentence"] for s in sentences if s["verdict"] == "contradicted"],
        }
