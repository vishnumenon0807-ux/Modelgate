"""Download an NLI model for the `judge: "nli"` hallucination check.

    pip install huggingface_hub
    python scripts/fetch_nli_model.py --out models/nli
    export MODELGATE_NLI_MODEL_DIR=models/nli

The repository must contain an ONNX export, a tokenizer.json and a config.json. If the one you
want has no ONNX file, export it yourself:

    pip install "optimum[onnxruntime]"
    optimum-cli export onnx --model <repo> --task text-classification models/nli

This script was written without access to the Hugging Face Hub, so the default repository
name and its file layout have not been checked. The self-test at the end tells you whether
what was downloaded works.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main(repo: str, out: Path) -> None:
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(repo)
    onnx_file = next((f for f in ("onnx/model.onnx", "model.onnx") if f in files), None)
    if onnx_file is None:
        candidates = [f for f in files if f.endswith(".onnx")]
        raise SystemExit(
            f"{repo} has no model.onnx (found {candidates or 'no ONNX files'}). See the export note above."
        )
    out.mkdir(parents=True, exist_ok=True)
    for source, target in (
        (onnx_file, "model.onnx"),
        ("tokenizer.json", "tokenizer.json"),
        ("config.json", "config.json"),
    ):
        if source not in files:
            raise SystemExit(f"{repo} has no {source}")
        shutil.copy(hf_hub_download(repo, source), out / target)
        print(f"saved {out / target}")

    from modelgate.nli import NliChecker

    checker = NliChecker(out)
    context = ["The warranty lasts 24 months and covers the battery."]
    for answer in (
        "The warranty covers the battery.",
        "The warranty does not cover the battery.",
        "Shipping is free.",
    ):
        result = checker.check(answer, context)["sentences"][0]
        print(
            f"  {answer:45s} -> {result['verdict']:12s} entailment {result['entailment']} contradiction {result['contradiction']}"
        )
    print(
        "expected: supported, contradicted, unsupported. If you see that, set MODELGATE_NLI_MODEL_DIR to", out
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="cross-encoder/nli-deberta-v3-xsmall")
    parser.add_argument("--out", type=Path, default=Path("models/nli"))
    args = parser.parse_args()
    main(args.repo, args.out)
