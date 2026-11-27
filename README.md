# modelgate

A model serving platform that keeps testing models after they are deployed. It serves scikit-learn models, ONNX models (PyTorch, XGBoost, LightGBM and others) and LLM endpoints behind one authenticated API, rolls new versions out gradually, and rolls them back on its own when live traffic shows they are worse.

To put it on a live server, read [docs/DEPLOY.md](docs/DEPLOY.md). For the security model and its limits, read [SECURITY.md](SECURITY.md).

## What it does

Serving
- Versioned model registry with four stages: staging, canary, production, archived
- Dynamic batching: concurrent requests are merged into one vectorised model call
- ONNX Runtime backend for models from any framework that exports to ONNX
- Canary routing by traffic weight, sticky per routing key
- Shadow deployments: a new version gets a copy of live traffic and answers nobody
- A/B tests: two versions split users, and a significance test says which one does better
- Explanations: for any prediction, which inputs pushed the answer and by how much
- Prediction logging on a background thread, so the database is never on the request path
- Stateless containers: model files live in PostgreSQL, so any replica can serve any version

Model testing
- Before traffic: holdout metrics, train/holdout gap, bootstrap bias-variance decomposition and group fairness. A version that fails the gate cannot be promoted.
- On live traffic: rolling accuracy from delayed labels, input and output drift (PSI and KS test), and for LLM versions a hallucination check on every answer (word matching, an NLI model, or an LLM judge).
- Retraining webhook: when live accuracy drops or inputs drift, your training pipeline is told
- Canary analysis: each cycle compares the canary with production on error rate, p95 latency, live accuracy and flagged-answer rate, then advances the weight, promotes or rolls back.

Security
- API keys with five roles, optional per-model scope, expiry and revocation. Keys are stored hashed.
- Per-key rate limiting (shared across replicas through Redis) and request size limits
- Model files must be skops or ONNX, neither of which can run code on load. Pickle is refused by default.
- Artifacts are checksummed and HMAC-signed, and verified before every load
- Security headers, strict Content-Security-Policy on the dashboard, SSRF checks on LLM endpoints
- An audit trail that records which key did what

Operations
- Database migrations applied at startup, safe with several replicas
- Prometheus metrics and alert rules, a Grafana dashboard, Alertmanager routing to Slack or email
- Optional Redis so several replicas share rate limits, see changes at once and elect one monitor
- Health and readiness probes, JSON logs, log retention
- Docker image that runs as non-root on a read-only filesystem, plus config for a single server (Caddy with automatic HTTPS), Render and Kubernetes

## Web console

Open `/console` on a running server. It is one page with four steps, and it works on a phone.

1. Connect: paste an API key. It stays in that browser tab.
2. Upload a model: pick a `.skops` or `.onnx` file, and optionally your training and test CSVs. The feature columns are read from the CSV header. You get the quality report on the page: test score, train/test gap, bias and variance, fairness per group, and whether it passed the gate.
3. Your models: every version with its stage, and buttons to make one live, start a canary or a shadow, stop it, or roll back.
4. Test a live model: fill a form with one input per feature (or load a random row from your CSV) and get the prediction and confidence, or run a whole CSV file through the model and see accuracy on it. Either way you can save the true answers as feedback, which feeds the live accuracy on the dashboard. "Why this answer?" shows which inputs pushed the prediction up or down.

Smaller conveniences on the same page:

- **Guest keys.** With `MODELGATE_GUEST_KEYS_ENABLED=true`, a visitor without a key can click "Get a guest key" and use the whole console for an hour on a model name of their own. See the section below before switching this on.
- **Report download.** Each report card can be saved as JSON or printed to PDF (the print view shows only the report). "Report" next to any version reopens its card.
- **Notes.** A free-text note per version, set at upload or later.
- **Delete.** Remove a version that takes no traffic, or a whole model. Both need a second click to confirm.
- **Copy as code.** After a prediction, the same request is shown as curl and Python with a copy button. The snippet says YOUR_API_KEY and never contains the key you are using.
- **CSV template.** Downloads a CSV with the right column headers for the selected model.
- **Dark and light mode.** A button in the header, remembered across both pages.

No model of your own yet? "Load the sample model" in step 2 registers a small iris flower classifier with its training and test data, so every step can be tried in a minute. Step 3 also has an "A/B test" button, and shows the running test's result.

![The console after uploading and testing a model](docs/console.png)

![Why this answer: each input's push on the prediction](docs/explain.png)

The console has no powers of its own. Each button makes the same API call you could make with curl, using the key you entered, so the roles apply as usual: a `client` key can only use step 4, a `deployer` key can do everything except save feedback. To let someone try the console on your server, create a `deployer` key limited to one model name and give them that, never the admin key.

## Architecture

```
            +--------- TLS proxy (Caddy / platform) ---------+
 client --> |  HTTPS, blocks /metrics from outside           |
            +-----------------------+------------------------+
                                    |
                    +---------------v------ modelgate process -------------------+
                    |  SecurityMiddleware: size cap, request id, headers         |
                    |  API key -> role -> model scope -> rate limit              |
                    |    |                                                       |
                    |    v                                                       |
                    |  Router ----> production version  (1 - w of traffic)       |
                    |    |    \---> canary version      (w of traffic)           |
                    |    v                                                       |
                    |  DynamicBatcher (per version) --> worker threads --> model |
                    |    |                                                       |
                    |    +--> log queue --> LogWriter thread --> prediction_logs |
                    |                                                            |
 labels --POST--->  |  /v1/feedback (labeler key) ----------> prediction_logs    |
                    |                                                            |
                    |  Monitor loop: live score, drift, hallucination rate,      |
                    |  canary analysis --> advance / promote / roll back         |
                    +----------------------------+-------------------------------+
                                                 |
                 PostgreSQL (or SQLite): registry, artifacts, keys, logs, events
                 Redis (optional): shared rate limits, cache invalidation, monitor lease
                 Prometheus -> Alertmanager -> Slack/email, Grafana dashboard
```

## Quick start (local)

Python 3.10 or newer.

```bash
pip install -e ".[dev]"
python scripts/train_example.py          # writes four example models to examples/out

export MODELGATE_ADMIN_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")

# terminal 1
MODELGATE_MONITOR_INTERVAL_S=0 MODELGATE_CANARY_MIN_REQUESTS=150 MODELGATE_RATE_LIMIT_RPS=0 uvicorn modelgate.main:app

# terminal 2 (same MODELGATE_ADMIN_KEY)
python scripts/demo.py
```

On Windows PowerShell:

```powershell
$env:MODELGATE_ADMIN_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:MODELGATE_MONITOR_INTERVAL_S = 0; $env:MODELGATE_CANARY_MIN_REQUESTS = 150; $env:MODELGATE_RATE_LIMIT_RPS = 0
uvicorn modelgate.main:app
```

Open a second PowerShell window, set the same `MODELGATE_ADMIN_KEY`, and run `python scripts/demo.py`.

The server refuses to start without `MODELGATE_ADMIN_KEY`. For throwaway experiments you can set `MODELGATE_AUTH_ENABLED=false` instead. Never do that on a server other people can reach.

The demo creates one key per role, registers a baseline, shows an overfit decision tree being blocked by the gate, rolls a better model out through a canary, forces a broken release past the gate and watches the monitor roll it back, shifts an input feature to trigger a drift alert, runs two LLM answers through the hallucination check, sends a set of requests that must be refused, and finally runs an ONNX export of the model as a shadow. Open http://127.0.0.1:8000 and paste the admin key to watch it. API docs are at `/docs`.

![The dashboard after a demo run](docs/dashboard.png)

Trimmed output from a real run:

```
=== 0. Create one key per job, each with the least access it needs
  client   key mg_czoSbCc... limited to model credit-risk

=== 2. An overfit model is stopped before it gets traffic
registered v2 from v2_tree.skops (format skops, by bootstrap-admin)
  holdout: {'accuracy': 0.8153, 'f1_macro': 0.8152}  train/holdout gap: 0.1847
  bias-variance: {'loss': 'zero_one', 'rounds': 15, 'expected_loss': 0.2032, 'bias': 0.1327, 'variance': 0.1344}
  diagnosis: high variance (overfitting): train accuracy is 0.185 above holdout accuracy (0.815)
v2 -> canary: BLOCKED by the gate: ['train/holdout gap 0.185 is above the maximum 0.15 (overfitting)']

=== 4. A broken release is forced past the gate and caught on live traffic
  monitor action: rollback v4: ['live accuracy 0.6308 vs production 0.863']

=== 6. An LLM version has every answer checked against its context
  A: The warranty lasts 60 months. It also covers water damage and theft worldwide.
     groundedness 0.0, flagged=True

=== 7. Security checks
  no key                           -> HTTP 401
  client key on another model      -> HTTP 403
  client key tries to roll back    -> HTTP 403
  client key posts labels          -> HTTP 403
  pickle upload                    -> HTTP 400

=== 8. An ONNX export of the forest runs as a shadow: it sees real traffic and answers nobody
registered v5 from v5_forest.onnx (format onnx, by bootstrap-admin)
v5 -> shadow (weight 1.0)
  callers were answered by {3: 600}, never by the shadow v5
  shadow handled 600 mirrored requests, agrees with production on 100.0% of them
  assessment: ready_for_canary (no worse than production on errors, latency and live score over the same requests)
```

## Saving a model for modelgate

Two formats are accepted. Neither can run code when the server loads it.

scikit-learn, as skops:

```python
import skops.io as sio

sio.dump(fitted_model, "model.skops")
```

Anything else, as ONNX:

```python
# scikit-learn
from skl2onnx import to_onnx

open("model.onnx", "wb").write(
    to_onnx(model, X[:1].astype("float32"), options={"zipmap": False}).SerializeToString()
)

# PyTorch
torch.onnx.export(net, example, "model.onnx", input_names=["x"], dynamic_axes={"x": {0: "batch"}})
```

XGBoost and LightGBM export through `onnxmltools`, TensorFlow through `tf2onnx`.

An ONNX model must take one 2-D float input `[batch, n_features]` with a dynamic batch axis. For outputs, modelgate understands a label tensor with optional probabilities (what skl2onnx writes), or a single float tensor of class scores or regression values. For a model that only returns scores, send `"task": "classification"` and `"classes": [...]` in the metadata, and scores are turned into probabilities with a softmax if they are not probabilities already.

Before an ONNX file reaches the runtime it is checked: files that reference external data or use custom operator domains are refused. One difference from skops: the bias-variance decomposition is skipped for ONNX, because an exported graph cannot be refitted. The holdout metrics, the train/holdout gap, fairness and the gate all still apply. Pickle and joblib files are refused unless you set `MODELGATE_ALLOW_PICKLE=true`.

ONNX inputs are float32. A row that sits exactly on a decision threshold can come out differently from the float64 original, which is why the test for this accepts 99% agreement and usually sees 100%.

## API

Send the key as `X-API-Key: <key>` or `Authorization: Bearer <key>`.

| Method and path | Permission | Purpose |
| --- | --- | --- |
| `POST /v1/models/{name}/versions` | deploy | Register a scikit-learn artifact (multipart: `artifact`, `metadata`, optional `train_data` and `eval_data` CSVs). Runs the offline evaluation. |
| `POST /v1/models/{name}/llm-versions` | deploy | Register an LLM configuration (provider, model id, system prompt, temperature, judge). |
| `PATCH /v1/models/{name}/versions/{v}` | deploy | Set a version's note. |
| `DELETE /v1/models/{name}/versions/{v}` | deploy | Delete a version that takes no traffic, with its artifact and logs. |
| `DELETE /v1/models/{name}?confirm={name}` | deploy | Delete a model and every version. The audit trail is kept. |
| `GET /v1/guest`, `POST /v1/guest` | none | Whether guest keys are on, and get one (only when enabled). |
| `POST /v1/models/{name}/versions/{v}/promote` | deploy | Move a version to `shadow`, `canary` (with a `weight`), `ab`, `production`, or back to `staging`. Canary, A/B and production are blocked if the gate fails, unless `force` is set. |
| `POST /v1/models/{name}/rollback` | deploy | Remove the canary, or restore the previous production version. |
| `POST /v1/admin/monitor/run` | deploy | Run one monitoring cycle now. |
| `POST /v1/models/{name}/sample` | deploy | Register the built-in sample model (iris flowers) under this name. |
| `POST /v1/models/{name}/explain` | predict | Which inputs pushed one prediction, and by how much. |
| `POST /v1/models/{name}/predict` | predict | Predict for one or more instances. Returns predictions, confidences and one `request_id` per instance. |
| `POST /v1/models/{name}/generate` | predict | Generate text. With `context`, the answer is checked for groundedness. Without it, `consistency_samples` runs a self-consistency check. |
| `POST /v1/feedback` | feedback | Attach true labels, and/or a `reward` for A/B tests, to earlier `request_id`s. |
| `GET /v1/models`, `/v1/models/{name}/versions/{v}` | read | Versions, stages and evaluation reports. |
| `GET /v1/models/{name}/experiment` | read | The running A/B test: both arms, the difference, p-value and verdict. |
| `GET /v1/models/{name}/history` | read | Requests, errors, latency and live accuracy per version over time. |
| `GET /v1/models/{name}/monitoring` | read | Live score, drift, hallucination rate and the current canary decision. |
| `GET /v1/models/{name}/events` | read | Audit trail of registrations, stage changes, alerts and rollbacks. |
| `GET /metrics` | read | Prometheus metrics (open without a key only if `MODELGATE_METRICS_PUBLIC=true`). |
| `POST /v1/admin/keys`, `GET /v1/admin/keys`, `DELETE /v1/admin/keys/{id}` | keys | Create, list and revoke API keys. |
| `GET /healthz`, `/readyz`, `/`, `/console` | none | Probes, the dashboard page and the web console (the pages show nothing until you enter a key). |

Roles and their permissions:

| Role | Permissions | Give it to |
| --- | --- | --- |
| `client` | predict | Applications that call the model |
| `labeler` | feedback | The job that reports true outcomes |
| `viewer` | read | Dashboards, Prometheus, people who only look |
| `deployer` | deploy, read, predict | Your training pipeline or CI |
| `admin` | everything, including keys | You |

`client` cannot post labels on purpose: whoever can post labels can make a healthy model look bad and trigger a rollback.

```bash
# create a key for an app, limited to one model and 20 requests per second
curl -X POST localhost:8000/v1/admin/keys -H "X-API-Key: $MODELGATE_ADMIN_KEY" \
  -H 'content-type: application/json' \
  -d '{"name":"web-app","role":"client","models":["credit-risk"],"rate_limit_rps":20}'

curl -X POST localhost:8000/v1/models/credit-risk/versions -H "X-API-Key: $MODELGATE_ADMIN_KEY" \
  -F artifact=@examples/out/v1_logreg.skops \
  -F train_data=@examples/out/train.csv -F eval_data=@examples/out/eval.csv \
  -F 'metadata={"feature_names":["f0","f1","f2","f3","f4","f5","f6","f7"],"target":"target","sensitive_feature":"group"}'

curl -X POST localhost:8000/v1/models/credit-risk/versions/1/promote -H "X-API-Key: $MODELGATE_ADMIN_KEY" \
  -H 'content-type: application/json' -d '{"stage":"production"}'

curl -X POST localhost:8000/v1/models/credit-risk/predict -H "X-API-Key: $CLIENT_KEY" \
  -H 'content-type: application/json' \
  -d '{"instances":[[0.1,-1.2,0.4,2.0,-0.3,0.8,1.1,-0.5]],"routing_key":"user-42"}'
```

## How the model tests work, and where they stop

**Live accuracy.** True labels arrive after the prediction (a loan defaults months later, a user clicks minutes later). Each served instance gets a `request_id`. When the label is known, post it to `/v1/feedback`. The monitor computes rolling accuracy (or MAE for regression) over the most recent labelled rows and compares it with the holdout score stored at registration. A drop larger than `accuracy_drop_alert` raises an alert. Limit: with no feedback there is no live accuracy. Drift is the fallback signal.

**Drift.** At registration the training data is reduced to decile bin proportions and a 500-value sample per feature. The monitor computes PSI and a two-sample KS test for each feature over the last `drift_window` requests, and PSI over the predicted class proportions. PSI below 0.10 is treated as stable, 0.10 to 0.25 as a warning, above 0.25 as an alert. Those cut-offs are the common industry rule of thumb, with no statistical guarantee behind them. Limit: numeric features only.

**Bias and variance.** These are properties of a learning algorithm on a dataset, so they are measured before deployment. The estimator is cloned and refitted on bootstrap resamples of the training set, and every refit predicts the same holdout rows. For squared loss the expected loss splits exactly into bias squared plus variance. For 0-1 loss the platform reports the Domingos (2000) definitions: bias is the error of the majority-vote prediction, variance is how often single refits disagree with that vote. Together with the train/holdout gap this gives the plain-language diagnosis (overfitting, underfitting or balanced). Limit: the decomposition refits the algorithm on the data you upload, so it cannot see a bug in your own training pipeline. In the demo, v4 was trained with its feature columns in the wrong order. Its decomposition looks healthy and it is the low holdout score and then the live accuracy that catch it.

**Fairness.** If the evaluation CSV has a sensitive column, the report gives accuracy, selection rate and true positive rate per group, plus the demographic parity and equal opportunity differences. The gate blocks a version when either difference is above `gate_max_fairness_gap`. Limit: binary classification, one sensitive column at a time.

**Hallucination.** This applies to LLM versions only. A classifier can be wrong but it cannot hallucinate. Four checks, cheapest first:
- Lexical groundedness (default when `context` is sent). Every sentence of the answer must share at least `support_threshold` of its content words with one context passage, and every number in it must appear in the context. No extra model call, so it can run on every request. It catches invented figures and off-context claims. It misses a contradiction written in the context's own words ("does not cover" versus "covers").
- NLI model (`"judge": "nli"`). A small local entailment model reads each answer sentence against the context and returns supported, contradicted or unsupported. It catches the contradiction the lexical check misses, runs in milliseconds and costs nothing per call. It needs a model: run `scripts/fetch_nli_model.py` and set `MODELGATE_NLI_MODEL_DIR`. Numbers missing from the context still count against a sentence.
- LLM judge (`"judge": "llm"`). A second model call lists the unsupported sentences. Better at meaning, and it doubles cost and latency. If the judge reply cannot be parsed, the lexical check is used.
- Self-consistency (no context, `consistency_samples` of 2 or more). The prompt is sampled several times at temperature 0.8 and the answers are compared. Low agreement means the model is guessing.

Answers scoring below the threshold come back with `"flagged": true`, and the flagged rate per version is tracked and used in canary analysis. None of these checks proves an answer is true. They measure support by the supplied context or agreement between samples.

## Canary rollout

`promote` to `canary` gives a version a share of traffic. Each monitor cycle looks at both versions since the canary's last stage change:

| Check | Roll back when |
| --- | --- |
| Error rate | canary exceeds production by more than `canary_max_error_rate_delta` |
| p95 latency | canary is more than `canary_max_latency_ratio` times production |
| Live score | canary accuracy is more than `canary_max_score_drop` below production (needs `min_labelled` labels on both) |
| Flagged answers | canary flagged rate exceeds production by more than `canary_max_flagged_delta` |

If no check fails and the canary has served `canary_min_requests`, the weight moves to the next value in `canary_steps`. After the last step the canary becomes production and the old version is archived, ready for a one-call rollback. Set `MODELGATE_AUTO_ROLLOUT=false` to get the decisions without the actions.

## Guest keys

For a public demo you do not want to hand-make a key for every visitor. With `MODELGATE_GUEST_KEYS_ENABLED=true`, `POST /v1/guest` (and the button in the console) issues a key without any login. This is off by default, because it lets strangers use your server. What a guest key can and cannot do:

- It works on one model name that the server picks (`guest-` plus random characters) and on nothing else. It cannot see or call other models, read `/metrics`, run the monitor, manage keys or register LLM versions.
- It expires after `MODELGATE_GUEST_KEY_MINUTES` (60). The monitor then deletes the guest's model, logs and key.
- It is limited to `MODELGATE_GUEST_RATE_LIMIT_RPS` (5) requests per second and `MODELGATE_GUEST_MAX_VERSIONS` (5) versions.
- Issuing is rationed: `MODELGATE_GUEST_KEYS_PER_IP_PER_HOUR` (3) per address and `MODELGATE_GUEST_KEYS_PER_HOUR` (30) in total. Addresses are stored as a hash.

What it does not protect against: a guest can still upload models, and every upload runs an evaluation on your CPU, so thirty guests an hour can keep a small server busy. Behind a proxy, the per-address limit depends on the proxy passing the real client address (the shipped Caddy config and Dockerfile do). Leave guest keys off on any server that also holds models you care about, or run the public demo as its own instance.

## Explanations

```bash
curl -X POST localhost:8000/v1/models/credit-risk/explain -H "X-API-Key: $KEY" \
  -H 'content-type: application/json' -d '{"instance": {"f0": 0.1, "f1": -1.2, "f2": 0.4, "f3": 2.0, "f4": -0.3, "f5": 0.8, "f6": 1.1, "f7": -0.5}}'
```

The answer lists every input with a contribution: how far it moved the model's score away from the score for an average training row. The score is the probability of the predicted class, or the predicted number for regression. The contributions are Shapley values estimated by permutation sampling, the same quantity SHAP's sampling explainer estimates, and they add up exactly to the gap between the average score and this row's score. The model is treated as a black box, so skops and ONNX models are explained the same way.

Limits: the model must have been registered with training data (the average row comes from it) and must expose probabilities. Features are switched one at a time between their real and average values, which builds unrealistic rows when features are strongly correlated, so read the numbers as a guide. It costs a few hundred model rows per call, so it is rate limited like a prediction and capped at 100 features.

## A/B tests

A canary asks "is the new version safe?" and acts on its own. An A/B test asks "which version is better?" and leaves the decision to you.

```bash
curl -X POST localhost:8000/v1/models/credit-risk/versions/4/promote -H "X-API-Key: $KEY" \
  -H 'content-type: application/json' -d '{"stage":"ab"}'            # B gets half of users
curl localhost:8000/v1/models/credit-risk/experiment -H "X-API-Key: $KEY"
```

Users are split by routing key, so one user always sees the same version. The outcome compared is, in order of preference: a `reward` you report per request through `/v1/feedback` (1 or 0 for a sale, or a number such as revenue), otherwise whether each prediction matched its true label, otherwise absolute error for regression. Yes/no outcomes use a two-proportion z-test and everything else Welch's t-test. The report gives both arms' means, the difference with a 95% confidence interval, the p-value and a verdict: `collecting`, `no_difference_yet`, `a_wins` or `b_wins`.

```bash
curl -X POST localhost:8000/v1/feedback -H "X-API-Key: $LABELER_KEY" -H 'content-type: application/json' \
  -d '{"items":[{"request_id":"<id from predict>","reward":1}]}'
```

The monitor never promotes or removes an A/B arm. End the test by making B live or moving it to `staging`. Two cautions: the challenger answers real users, so the quality gate applies to it, and checking the result repeatedly and stopping at the first p-value under 0.05 finds differences that are not there. Decide the sample size first. A canary and an A/B test both split live traffic, so starting one ends the other.

## Retraining webhook

Set `MODELGATE_RETRAIN_WEBHOOK_URL` and the monitor POSTs to it when live accuracy drops below the baseline or inputs drift:

```json
{"event": "retrain_requested", "reason": "performance_alert", "model": "credit-risk", "version": 3,
 "detail": {"metric": "accuracy", "live": 0.71, "baseline": 0.865, "drop": 0.155}, "time": "2026-11-16T10:44:00Z"}
```

With `MODELGATE_RETRAIN_WEBHOOK_SECRET` set, each call carries `X-Modelgate-Signature: sha256=<HMAC of the body>` so the receiver can check where it came from. Calls are limited to one per model per `MODELGATE_RETRAIN_WEBHOOK_COOLDOWN_S` (an hour by default), retried on network errors and 5xx, and recorded in the audit trail as `retrain_requested` with whether delivery worked. `scripts/retrain_receiver_example.py` is a receiver to start from. The loop closes when your training job registers the new model here and promotes it to shadow or canary.

## Shadow deployments

A canary puts real users on a new model. A shadow does not. `promote` to `shadow` makes a version receive a copy of production requests (all of them, or a `weight` share). Its predictions are logged and compared, and never returned.

```bash
curl -X POST localhost:8000/v1/models/credit-risk/versions/5/promote -H "X-API-Key: $KEY" \
  -H 'content-type: application/json' -d '{"stage":"shadow"}'
curl localhost:8000/v1/models/credit-risk/monitoring -H "X-API-Key: $KEY"    # see the "shadow" section
```

The report gives, over the same requests: how often the shadow agreed with production, both versions' error rate and p95 latency, both versions' live accuracy once labels arrive (a shadow row is scored with the label of the production request it mirrors), and a verdict: `collecting`, `not_ready` or `ready_for_canary`. The verdict is advice. The monitor never promotes or removes a shadow on its own.

Rules: a shadow skips the evaluation gate (it answers nobody, so this is the safe place for a model that fails it), it must take the same features as production, mirroring happens after the caller has their answer, a failing or slow shadow cannot affect production (mirrored requests are dropped beyond `MODELGATE_SHADOW_MAX_PENDING` waiting), and requests served by a canary are not mirrored. Shadowing is for `predict` models. LLM versions are not mirrored, since that would double provider cost.

Move it on with `{"stage":"canary"}`, or stop it with `{"stage":"staging"}`.

## Running several replicas

One process needs nothing extra. With more than one, set `MODELGATE_REDIS_URL` and three things change:

- **Rate limits are shared.** One token bucket per key lives in Redis and is updated atomically, so a key limited to 50 requests per second gets 50 in total, not 50 per replica.
- **Changes arrive at once.** A promotion, rollback or key revocation is published to all replicas. Without Redis each replica notices when its own cache expires (1 second for routes, 10 for keys).
- **One monitor acts.** Every replica runs the monitor loop, and a lease in Redis lets exactly one act per cycle. If that replica dies, another takes the lease after three intervals.

Redis is never required for serving. If it is slow or down, rate limiting falls back to per-replica limits within a quarter of a second, a circuit breaker stops requests from waiting on it, and the monitor loop pauses (skipping a cycle is safe, two replicas acting on one canary is not). `/readyz` reports Redis as `ok`, `unreachable` or `not configured`.

## Dashboards and alerts

The built-in dashboard at `/` shows each model's versions and traffic split, live accuracy against the baseline, drift, the canary, shadow and A/B status in plain words, charts of requests, live accuracy and response time over the last 1, 6 or 24 hours, and a readable event log.

![The dashboard during an A/B test](docs/dashboard.png)

`docker compose up` also starts Grafana (http://localhost:3000, user `admin`, password from `GRAFANA_PASSWORD`) with a provisioned dashboard: traffic, errors and latency per version, traffic share during rollouts, live accuracy against the baseline, drift, shadow agreement, hallucination rate, rejected and rate-limited requests, and platform health.

Alerts fire in Prometheus (`deploy/alerts.yml`, 11 rules) and are delivered by Alertmanager (`deploy/alertmanager/alertmanager.yml`). To get them in Slack, put an incoming-webhook URL in `deploy/alertmanager/secrets/slack_url`. Alerts marked `page` (accuracy dropped, high error rate, no monitor leader) go to the urgent receiver and repeat hourly. The rest repeat every four hours. The file has a commented email block for a second channel.

## Configuration

Every field in `src/modelgate/config.py` can be set with a `MODELGATE_` environment variable. The main ones:

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODELGATE_DATABASE_URL` | `sqlite:///./modelgate.db` | SQLite for one process, PostgreSQL beyond that. `postgres://` and `postgresql://` URLs from hosting providers work as given. |
| `MODELGATE_REDIS_URL` | unset | Redis for shared rate limits, instant invalidation and the monitor lease. Needed only with more than one replica. |
| `MODELGATE_ADMIN_KEY` | unset | Bootstrap admin key, 16 characters or more. Required while auth is on and no other key exists. |
| `MODELGATE_AUTH_ENABLED` | true | Turn off only for local experiments. |
| `MODELGATE_SIGNING_KEY` | unset | When set, artifacts are HMAC-signed and verified on load. |
| `MODELGATE_ALLOW_PICKLE` | false | Accept joblib and pickle artifacts. Lets any deployer run code on the server. |
| `MODELGATE_RATE_LIMIT_RPS` | 50 | Requests per second per key (burst `MODELGATE_RATE_LIMIT_BURST`, default 100). 0 turns it off. |
| `MODELGATE_METRICS_PUBLIC` | false | Serve `/metrics` without a key. Only behind a proxy that blocks the path. |
| `MODELGATE_DOCS_ENABLED` | true | Serve `/docs` and the OpenAPI schema. |
| `MODELGATE_LOG_INPUTS` | true | Store request inputs. Drift monitoring needs them. |
| `MODELGATE_LOG_RETENTION_DAYS` | 30 | Delete prediction logs older than this. 0 keeps them. |
| `MODELGATE_LLM_ALLOWED_HOSTS` | empty | Hosts an LLM version may call. Empty allows any public host and refuses private addresses. |
| `MODELGATE_GUEST_KEYS_ENABLED` | false | Let visitors get a short-lived key limited to one model name. See "Guest keys". |
| `MODELGATE_RETRAIN_WEBHOOK_URL` | unset | Called when live accuracy drops or inputs drift. `..._SECRET` signs the call, `..._COOLDOWN_S` (3600) limits it per model. |
| `MODELGATE_AB_MIN_OUTCOMES` | 30 | Outcomes each A/B arm needs before a verdict. |
| `MODELGATE_DRIFT_MIN_ROWS` | 200 | Requests needed before drift is judged. |
| `MODELGATE_NLI_MODEL_DIR` | unset | Folder with the NLI model for `judge: "nli"`. |
| `MODELGATE_ONNX_THREADS` | 1 | Threads ONNX Runtime uses inside one model call. |
| `MODELGATE_SHADOW_MAX_PENDING` | 500 | Mirrored requests allowed to wait before new ones are dropped. |
| `MODELGATE_MAX_BATCH_SIZE` | 64 | Rows per model call. 1 turns batching off. |
| `MODELGATE_MAX_BATCH_WAIT_MS` | 5 | Longest a request waits for others to join its batch. |
| `MODELGATE_MONITOR_INTERVAL_S` | 30 | Seconds between monitor cycles. 0 turns the loop off. |
| `MODELGATE_GATE_MIN_SCORE` | 0.70 | Minimum holdout accuracy (or R2) to take traffic. |
| `MODELGATE_GATE_MAX_GENERALISATION_GAP` | 0.15 | Largest allowed train minus holdout score. |
| `MODELGATE_CANARY_STEPS` | `0.10,0.25,0.50` | Traffic shares a canary moves through. |
| `MODELGATE_CANARY_MIN_REQUESTS` | 200 | Requests a canary must serve before each decision. |
| `MODELGATE_GROUNDEDNESS_THRESHOLD` | 0.70 | Answers scoring below this are flagged. |

The gate thresholds are starting points. Pick them per model.

## Performance

Measured on a 2-core Linux sandbox with the load generator on the same machine as the server. The model is a 60-tree random forest. Your numbers will differ. Rerun the scripts on your own hardware before quoting any figure.

The model call alone, with no HTTP layer (`scripts/bench_batching.py`, 20,000 single-row requests from 64 concurrent callers):

| | Throughput | p50 | p95 |
| --- | --- | --- | --- |
| scikit-learn, no batching | 184 req/s | 337 ms | 404 ms |
| scikit-learn, batching (64 rows, 5 ms) | 15,091 req/s | 4.0 ms | 5.4 ms |
| ONNX, no batching | 3,153 req/s | 19 ms | 27 ms |
| ONNX, batching (64 rows, 5 ms) | 65,570 req/s | 0.9 ms | 1.2 ms |

scikit-learn's `predict_proba` on this forest takes about 3 ms whether it gets 1 row or 64, so batching is worth 80 times. ONNX Runtime takes about 0.008 ms for one row, so the same model is 17 times faster before any batching and 4 times faster with it.

The Docker container end to end over HTTP, with authentication on and logging to PostgreSQL (`scripts/load_test.py`, 8,000 single-row requests, 64 connections):

| | Throughput | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| scikit-learn, batching off | 153 req/s | 415 ms | 487 ms | 542 ms |
| scikit-learn, batching on | 1,436 to 1,819 req/s | 29 to 33 ms | 59 to 87 ms | 169 to 266 ms |
| ONNX, batching on | 1,647 req/s | 33 ms | 63 ms | 186 ms |

Over HTTP the ONNX model is barely faster, because on two cores shared with the load generator the Python web layer is the limit once the model call is this cheap. The range in the middle row is two runs: the lower one was taken with a second replica, Redis, Prometheus and Alertmanager running on the same two cores. The container used about 180 MB of memory at idle with four models loaded.

Three things learnt while measuring, all left in the code:
- The first load test used httpx as its client and reported 261 req/s with batching on. The server-side latency histogram showed every request finishing in under 25 ms, so the client was the bottleneck. `load_test.py` now sends prebuilt requests over plain asyncio streams.
- The log writer used to commit rows as they arrived. It now collects for 250 ms and writes one transaction, which keeps it from competing with request handling for the GIL.
- Authentication sits on the hot path, so keys are resolved from a 10 second in-memory cache and the dependency is async. A database lookup or a thread hop per request would cost more than the model call.

## What has been verified and what has not

Verified:
- 97 tests pass on SQLite and on PostgreSQL 16, with a real Redis server for the shared-state tests. Set `MODELGATE_TEST_DATABASE_URL` and `MODELGATE_TEST_REDIS_URL` to run them against your own.
- The Docker image builds from the Dockerfile and runs as a non-root user on a read-only filesystem with all capabilities dropped. The full demo, including the ONNX shadow step, was run against that container with PostgreSQL and Redis.
- Two replicas sharing PostgreSQL and Redis: a key limited to 5 requests per second got 107 of 200 requests through when alternating between replicas (burst of 100 plus refill), a key revoked on one replica was refused by the other 17 ms later, a rollback on one changed routing on the other in 35 ms, and exactly one replica held the monitor lease. When the lease holder was killed, the other took over in 6.7 seconds with a 2 second interval.
- Alerting end to end with the real Prometheus 2.53 and Alertmanager 0.27 binaries: `promtool` accepts the 11 rules, `amtool` accepts the routing config, and an alert fired by Prometheus arrived at a test webhook in Slack format, as did manually sent `page` alerts on the urgent route.
- All 24 queries in the Grafana dashboard are valid PromQL, and 23 returned data from a live server (the last one charts Redis errors, and there were none).
- The seven small console features were driven in Chrome by a script: a guest key obtained from the page and the name field locked to the guest's model, a report downloaded as JSON and checked in print view, a note saved, the curl snippet copied to the clipboard (without the real key in it), a CSV template downloaded, a version and a model deleted with the two-click confirm, and the theme toggled and remembered on the dashboard.
- The newer console features and the redesigned dashboard were driven in Chrome by a script: sample model loaded and made live, a prediction explained with bars drawn, an A/B test started from the page and its result shown after 400 requests with rewards (B at 47.1% against A at 31.4%, p = 0.0014), dashboard charts drawn, no script errors, no sideways scrolling on a phone.
- The image was rebuilt at 0.5.0 and, running hardened on PostgreSQL, registered the sample model, made it live, explained a prediction and served the history endpoint and both pages.
- The retraining webhook delivered a signed call to the example receiver, and the receiver refused a call signed with the wrong secret.
- The web console was driven end to end in Chrome by a script: wrong key refused, model uploaded with CSVs, report shown, version made live, a prediction made from the form, feedback saved, a 1,500 row CSV run with its accuracy shown, an overfit model blocked by the gate with the reason on screen, an ONNX model started as a shadow. No script errors, and on a 390 px phone screen the page does not scroll sideways.
- The built-in dashboard page loads in Chrome under its Content-Security-Policy, takes a key and renders live data (screenshot above).
- HTTPS through Caddy with the shipped Caddyfile: HTTP/2, HSTS, and `/metrics` answering 404 from outside. This was tested with a locally issued certificate.
- The pinned dependencies had no known vulnerabilities in pip-audit on 16 November 2026, and each has a Python 3.12 Linux wheel.

Not verified:
- **The NLI model.** The machine this was built on cannot reach the Hugging Face Hub. The NLI code path is tested with a small stand-in model that has the right file layout and tensor shapes and no language ability. `scripts/fetch_nli_model.py` has never run, its default repository name is from memory, and no real NLI model has been through this code. Run the script and read its self-test output before you rely on `judge: "nli"`.
- **Grafana itself.** The Grafana binary could not be downloaded, so the dashboard JSON and provisioning files have not been loaded by Grafana. The queries are checked, the panel layout is not.
- **Real Slack delivery.** Alerts reached a local test receiver. Nothing was sent to Slack or by email.
- **ONNX models from PyTorch, XGBoost or LightGBM.** The tests cover scikit-learn exports and hand-built graphs shaped like a PyTorch export. No model from those frameworks was run.
- **The base image.** Docker Hub is also unreachable from that machine, so the image was built on a stand-in base made from its own Python 3.13. The Dockerfile's default, `python:3.12-slim`, has not been built. It is now about 1 GB with ONNX Runtime and the scientific stack.
- **Let's Encrypt.** Certificate issuance for a real domain needs a public server.
- **Render.** `render.yaml` follows Render's published Blueprint format and has not been deployed.
- **Kubernetes.** The manifest parses and mirrors the tested container settings. It has not been applied to a cluster.
- **docker-compose files.** Both pass `docker compose config`. They were not started, because the PostgreSQL, Redis, Caddy, Prometheus, Alertmanager and Grafana images could not be pulled. Each of those except Grafana and Caddy's Let's Encrypt step was exercised as a local binary with the same config files.
- **The GitHub Actions workflow** has not run.
- **Windows.** Everything was tested on Linux with Python 3.13.
- **No external security review.** See SECURITY.md.

## Design decisions and limits

- **Threads and the GIL.** Inference runs in worker threads. scikit-learn tree ensembles hold the GIL for much of a call, which is why one large batched call beats many small parallel ones for them. ONNX Runtime releases the GIL, so ONNX models scale with `MODELGATE_MAX_CONCURRENT_BATCHES`.
- **Artifacts in the database.** This keeps containers stateless, which is what makes cheap hosting and multiple replicas simple. It suits scikit-learn models (kilobytes to tens of megabytes). Models in the gigabytes belong in object storage.
- **Logging can drop rows.** If the database falls far behind, the log queue fills and rows are dropped and counted in `modelgate_log_dropped_total`. Serving stays up at the cost of monitoring data. That trade-off is deliberate.
- **Monitoring reads from the primary database.** At high volume the prediction log belongs in a column store or a stream, with the monitor reading aggregates.
- **Without Redis, rate limits are per process**, so they multiply with the replica count. Set `MODELGATE_REDIS_URL` when you run more than one.
- **A shadow doubles inference work** for the share of traffic it mirrors. Size the server for it, or mirror a fraction.
- **Sticky routing needs a routing key.** Requests without one are split at random per request.
- **LLM weights are not hosted.** An LLM version is a provider configuration (any OpenAI-compatible endpoint). The platform versions the configuration, routes traffic and checks answers.

## Roadmap

1. Categorical inputs (every feature must be a number today)
2. Key management in the console
3. Sequential testing for A/B tests, so results can be checked as they arrive
4. OIDC login for admin actions in place of a static admin key
5. Shadowing for LLM versions, with a cost cap

## Project layout

```
src/modelgate/
  api.py            HTTP endpoints, authorisation, traffic mirroring, app wiring
  security.py       API keys, roles, rate limiter, safe model loading, signing, HTTP hardening
  registry.py       versions, stages, routing table, model cache
  onnx_backend.py   ONNX Runtime sessions and model checks
  shared.py         Redis: shared rate limits, invalidation, monitor lease
  batching.py       dynamic batcher
  logwriter.py      background prediction logging
  monitor.py        live score, drift, canary and shadow analysis, automatic actions, log retention
  nli.py            NLI hallucination check
  explain.py        per-prediction explanations (sampled Shapley values)
  experiment.py     A/B test statistics
  webhook.py        retraining webhook delivery
  samples.py        the built-in sample model
  monitoring/
    drift.py        PSI and KS drift
    evaluation.py   holdout metrics, bias-variance, fairness, promotion gate
    groundedness.py lexical, self-consistency and LLM-judge hallucination checks
  llm.py            LLM providers
  db.py             tables and the migration runner
  migrations/       Alembic migrations
  metrics.py, config.py, schemas.py
  console.html      web console: upload, promote and test models
  dashboard.html    live monitoring page
scripts/            train_example.py, demo.py, smoke_test.py, load_test.py, bench_batching.py, fetch_nli_model.py,
                    retrain_receiver_example.py
tests/              97 tests: units, API flows, security, ONNX, shadow, Redis, NLI, explanations, A/B, webhook, guests
deploy/
  caddy/            HTTPS proxy config
  grafana/          dashboard and provisioning
  alertmanager/     alert routing
  k8s/              Kubernetes manifest
  prometheus.yml, alerts.yml
docs/DEPLOY.md      hosting guide
SECURITY.md         threat model and known gaps
Dockerfile, docker-compose.yml (local), docker-compose.prod.yml (live server), render.yaml
```
