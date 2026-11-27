"""ONNX Runtime backend.

Any framework that exports to ONNX can be served: scikit-learn (skl2onnx), XGBoost and LightGBM
(onnxmltools), PyTorch (torch.onnx.export), TensorFlow (tf2onnx). An ONNX file is a graph of
standard operators, so loading it cannot run code from the file. ONNX Runtime also releases the
GIL while it computes, which lets inference threads run in parallel.

The model must take one 2-D float input of shape [batch, n_features] with a dynamic batch axis.
Recognised outputs:
  - a label tensor (int or string) with optional probabilities, as skl2onnx produces
  - a single float tensor: class scores [batch, n_classes] or regression values [batch] / [batch, 1]
"""

from __future__ import annotations

from typing import Any

import numpy as np

ALLOWED_DOMAINS = {"", "ai.onnx", "ai.onnx.ml", "com.microsoft"}
_LABEL_TYPES = {"tensor(int64)", "tensor(int32)", "tensor(string)"}
_FLOAT_TYPES = {"tensor(float)": np.float32, "tensor(double)": np.float64}


class OnnxRejected(Exception):
    pass


def _quiet(ort) -> None:
    """Switch off ONNX Runtime's usage telemetry where the build has it. A model server should not phone home."""
    try:
        ort.disable_telemetry_events()
    except Exception:
        pass


def inspect_model(data: bytes) -> None:
    """Static checks before the file reaches the runtime."""
    import onnx

    try:
        model = onnx.load_from_string(data)
    except Exception as exc:
        raise OnnxRejected(f"artifact is not a readable ONNX model: {exc}") from exc
    domains = {op.domain for op in model.opset_import}
    unknown = sorted(domains - ALLOWED_DOMAINS)
    if unknown:
        raise OnnxRejected(f"model uses custom operator domains that are not allowed: {unknown}")

    def tensors(graph):
        yield from graph.initializer
        for sparse in graph.sparse_initializer:
            yield sparse.values
            yield sparse.indices
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.HasField("t"):
                    yield attribute.t
                yield from attribute.tensors
                if attribute.HasField("g"):
                    yield from tensors(attribute.g)
                for sub in attribute.graphs:
                    yield from tensors(sub)

    # External data makes the runtime open other files on the server. A model must be self-contained.
    for tensor in tensors(model.graph):
        if tensor.data_location == onnx.TensorProto.EXTERNAL or len(tensor.external_data) > 0:
            raise OnnxRejected(
                "model references external data files, export it as a single self-contained file"
            )


class OnnxEstimator:
    """Wraps an ONNX Runtime session behind the predict interface the rest of the platform uses."""

    def __init__(
        self,
        data: bytes,
        n_features: int,
        task: str | None = None,
        classes: list | None = None,
        threads: int = 1,
    ) -> None:
        import onnxruntime as ort

        _quiet(ort)

        inspect_model(data)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        try:
            self._session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise OnnxRejected(f"ONNX Runtime could not load the model: {exc}") from exc

        inputs = self._session.get_inputs()
        if len(inputs) != 1 or inputs[0].type not in _FLOAT_TYPES:
            raise OnnxRejected(
                "the model must take exactly one float tensor input of shape [batch, n_features]"
            )
        shape = inputs[0].shape
        if len(shape) != 2:
            raise OnnxRejected(f"the model input must be 2-D, got shape {shape}")
        if isinstance(shape[0], int) and shape[0] != 1 and shape[0] > 0:
            raise OnnxRejected("the model has a fixed batch size, export it with a dynamic batch axis")
        if isinstance(shape[1], int) and shape[1] != n_features:
            raise OnnxRejected(
                f"the model takes {shape[1]} features, metadata.feature_names has {n_features}"
            )
        self._fixed_batch_one = shape[0] == 1
        self._input_name = inputs[0].name
        self._dtype = _FLOAT_TYPES[inputs[0].type]
        self.n_features_in_ = n_features

        outputs = self._session.get_outputs()
        self._label_index = next((i for i, o in enumerate(outputs) if o.type in _LABEL_TYPES), None)
        self._score_index = next(
            (i for i, o in enumerate(outputs) if o.type in _FLOAT_TYPES or o.type.startswith("seq(map(")),
            None,
        )
        if self._label_index is None and self._score_index is None:
            raise OnnxRejected(f"no usable output found, outputs are {[(o.name, o.type) for o in outputs]}")
        self._score_is_map = self._score_index is not None and outputs[self._score_index].type.startswith(
            "seq(map("
        )
        self._classes = list(classes) if classes else None

        if task is None:
            if self._label_index is not None:
                task = "classification"
            else:
                probe = self._scores(np.zeros((2, n_features)))
                task = "classification" if probe.ndim == 2 and probe.shape[1] > 1 else "regression"
        self.task = task
        self._estimator_type = "classifier" if task == "classification" else "regressor"

    def _run(self, X: np.ndarray) -> list:
        X = np.ascontiguousarray(X, dtype=self._dtype)
        if self._fixed_batch_one and len(X) != 1:
            parts = [self._session.run(None, {self._input_name: X[i : i + 1]}) for i in range(len(X))]
            return [
                np.concatenate([p[j] for p in parts])
                if isinstance(parts[0][j], np.ndarray)
                else sum((p[j] for p in parts), [])
                for j in range(len(parts[0]))
            ]
        return self._session.run(None, {self._input_name: X})

    def _scores_from(self, outputs: list) -> np.ndarray | None:
        if self._score_index is None:
            return None
        raw = outputs[self._score_index]
        if self._score_is_map:
            if self._classes is None:
                self._classes = sorted(raw[0].keys()) if raw else []
            return np.asarray([[row[c] for c in self._classes] for row in raw], dtype=float)
        return np.asarray(raw, dtype=float)

    def _scores(self, X: np.ndarray) -> np.ndarray:
        return self._scores_from(self._run(X))

    @staticmethod
    def _as_probabilities(scores: np.ndarray) -> np.ndarray:
        """Leave probabilities alone, turn raw logits into probabilities with a softmax."""
        if scores.ndim == 1 or scores.shape[1] == 1:  # one score per row: probability of the positive class
            positive = scores.reshape(-1)
            if positive.min() < 0 or positive.max() > 1:
                positive = 1 / (1 + np.exp(-positive))
            return np.column_stack([1 - positive, positive])
        sums = scores.sum(axis=1)
        if scores.min() >= 0 and np.allclose(sums, 1.0, atol=1e-3):
            return scores
        shifted = np.exp(scores - scores.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)

    def predict_with_confidence(self, X: np.ndarray) -> tuple[list, list | None]:
        outputs = self._run(X)
        scores = self._scores_from(outputs)
        if self.task == "regression":
            source = scores if scores is not None else np.asarray(outputs[self._label_index], dtype=float)
            return source.reshape(len(X), -1)[:, 0].tolist(), None
        probabilities = self._as_probabilities(scores) if scores is not None else None
        if self._label_index is not None:
            labels = np.asarray(outputs[self._label_index]).reshape(-1).tolist()
        else:
            winners = probabilities.argmax(axis=1)
            classes = self._classes if self._classes else list(range(probabilities.shape[1]))
            if len(classes) != probabilities.shape[1]:
                raise ValueError(
                    f"model returned {probabilities.shape[1]} class scores, metadata.classes has {len(classes)}"
                )
            labels = [classes[i] for i in winners]
        confidences = probabilities.max(axis=1).round(6).tolist() if probabilities is not None else None
        return labels, confidences

    def predict_scores(self, X: np.ndarray) -> np.ndarray | None:
        """Class probabilities [n, classes], or regression values [n]. None if the model only returns labels."""
        outputs = self._run(np.asarray(X))
        scores = self._scores_from(outputs)
        if self.task == "regression":
            source = scores if scores is not None else np.asarray(outputs[self._label_index], dtype=float)
            return source.reshape(len(X), -1)[:, 0]
        return self._as_probabilities(scores) if scores is not None else None

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.predict_with_confidence(np.asarray(X))[0])
