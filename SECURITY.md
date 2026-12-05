# Security

What modelgate defends against, how, and what is left for you to handle. Read the last section before putting real data behind it.

## Controls

| Threat | Control | Where |
| --- | --- | --- |
| Anyone on the internet calling the API | Every endpoint except `/healthz`, `/readyz` and the static dashboard page needs an API key. The server refuses to start with authentication on and no key configured. | `api.py: require, check_startup` |
| A leaked key doing everything | Five roles (admin, deployer, client, labeler, viewer), each limited to its job. Keys can be limited to named models, given an expiry date and revoked. | `security.py: ROLES` |
| Database leak exposing keys | Only the SHA-256 of each key is stored. Keys carry 256 bits of randomness, so the hash cannot be brute-forced. A key is shown once, at creation. | `security.py: generate_key` |
| A client flooding the service | Token-bucket rate limit per key, with a per-key override, shared across replicas when Redis is configured. Request bodies are capped by size, including chunked uploads. Batch size and prompt length are capped by the request schema. | `security.py: RateLimiter, SecurityMiddleware` |
| A model file that runs code when loaded | Artifacts must be skops (objects rebuilt only from an allowlist of types) or ONNX (a graph of standard operators). Pickle and joblib files are refused unless `MODELGATE_ALLOW_PICKLE=true`. | `security.py: load_estimator` |
| An ONNX file that makes the runtime read server files | ONNX models that reference external data files, or that use custom operator domains, are refused before they reach ONNX Runtime. Only the CPU provider is enabled. | `onnx_backend.py: inspect_model` |
| A crafted decision tree crashing the process | Every tree's node arrays are bounds-checked after loading, and children must come after their parent, which rules out cycles. | `security.py: validate_trees` |
| A zip bomb as an artifact | The archive's uncompressed size is checked before it is read. | `security.py: load_estimator` |
| Someone with database access swapping a model | SHA-256 checksum on every load. With `MODELGATE_SIGNING_KEY` set, an HMAC signature as well, which a database-only attacker cannot forge. Verified before a version can be promoted and whenever a replica loads it. | `security.py: verify_artifact` |
| A bad model being pushed to users | The evaluation gate, canary rollout and automatic rollback. `force` is recorded in the audit trail with the key that used it. | `registry.py`, `monitor.py` |
| Poisoned feedback forcing a rollback | Posting labels needs the `labeler` role, which `client` keys do not have. A labeler key limited to one model cannot label another model's predictions. | `api.py: feedback` |
| An LLM version pointed at an internal service (SSRF) | `base_url` must be http or https and must not resolve to a private, loopback or link-local address, unless the host is listed in `MODELGATE_LLM_ALLOWED_HOSTS`. | `security.py: check_llm_url` |
| Provider API keys ending up in the database | An LLM version stores the name of an environment variable, never the key. | `llm.py` |
| NaN or infinity poisoning statistics | Rejected by the request schema. Validation errors never echo the input back. | `schemas.py`, `api.py` |
| Clickjacking, content sniffing, script injection in the dashboard | `X-Frame-Options: DENY`, `nosniff`, a hash-based Content-Security-Policy with no `unsafe-inline`, HSTS when served over HTTPS. All dashboard values are HTML-escaped. | `security.py: SecurityMiddleware, page_csp` |
| Path traversal through model names | Names must match `^[a-z0-9][a-z0-9_-]{0,62}$`. Artifacts are database rows, not files. | `api.py: NAME_RE` |
| Container breakout making things worse | Non-root user, read-only root filesystem, all capabilities dropped, no privilege escalation. | `Dockerfile`, compose and Kubernetes files |
| Eavesdropping | TLS at the proxy (Caddy with Let's Encrypt, or your platform's). The app itself speaks plain HTTP and must never be exposed directly. | `deploy/caddy/Caddyfile` |
| A risky model reaching users too early | Shadow stage: the model runs on copies of real requests and its answers are discarded. A failing or slow shadow cannot affect production responses. | `api.py: _mirror` |
| Redis being a way in or a way to take the service down | Redis holds only counters, a lease and invalidation messages, never keys or data. It is password protected and has no public port in the shipped configs. If it is unreachable, serving continues on local limits. | `shared.py` |
| Someone faking a retraining request to your pipeline | Webhook calls are signed with HMAC-SHA256 over the body when a secret is set. The URL comes from server configuration, never from an API caller, and redirects are not followed. | `webhook.py` |
| Explanations used to overload the server | The explain endpoint is rate limited like predict, capped at 128 permutations and 100 features, and runs off the event loop. | `api.py: explain` |
| Public demo visitors reaching other people's models | Guest keys are off by default. When on, each is limited to one server-chosen model name, a low rate, a few versions and an hour, and is refused on every whole-server endpoint. Issuing is rationed per address and in total. Expired guests' models are deleted. | `api.py: create_guest_key`, `monitor.py: purge_guests` |
| A key for one model reading everything | `/metrics` and the monitor trigger refuse keys that are limited to certain models. | `api.py: require(whole_server=True)` |
| Deleting by accident | Deleting a model needs `?confirm=<name>`. Versions taking traffic cannot be deleted. Deleted version numbers are never reused, and the audit trail is kept. | `registry.py: delete_version, delete_model` |
| Not knowing who did what | Every registration, promotion, rollback, gate block and key change is an event with the acting key's name. Rejected keys are logged and counted. | `events` table, `/metrics` |
| Vulnerable dependencies | Versions are pinned in `constraints.txt` and scanned with pip-audit in CI. | `.github/workflows/ci.yml` |
| Storing personal data longer than needed | Prediction logs are deleted after `MODELGATE_LOG_RETENTION_DAYS`. `MODELGATE_LOG_INPUTS=false` stops inputs being stored at all. | `monitor.py: purge_old_logs` |

Most rows have a test in `tests/test_security.py` or `tests/test_api.py`. The exceptions are TLS, container hardening and dependency scanning, which were checked by hand (see the README), and dashboard escaping and provider key handling, which follow from how the code is written and have no test.

## What is not covered

- **No independent review.** This code has automated tests and has not been through a penetration test or an external security audit. Do not put regulated data (health, payments) behind it on the strength of this document.
- **Volumetric attacks.** The rate limit is per key and per process. It does nothing against a flood of unauthenticated requests. Use your host's or CDN's DDoS protection.
- **Without Redis, rate limits multiply with replicas.** Each replica keeps its own buckets. Set `MODELGATE_REDIS_URL` to share them. While Redis is down the limits are per replica again.
- **Anyone who can write to Redis can interfere.** They could reset rate-limit buckets, make replicas drop their caches, or hold the monitor lease so that no canary is ever judged. They cannot read keys or change which model is served. Keep Redis private and password protected.
- **ONNX Runtime telemetry.** The ONNX Runtime build used here logs a telemetry message at start. modelgate calls its `disable_telemetry_events()` switch, but I did not inspect the network to confirm that nothing is sent. If that matters to you, block outbound traffic from the app except to your database, Redis and LLM provider.
- **ONNX Runtime is a large native library.** The static checks here close the known file-access route. A parser bug in the runtime itself would not be caught, so keep it updated.
- **The NLI model is loaded from a folder you configure** and is trusted as given. Only put models there that you downloaded yourself from a source you trust.
- **A shadow sees production inputs.** Whoever can register and shadow a model can have it process real traffic. That needs a deployer key.
- **The admin key is a static secret in an environment variable.** There is no single sign-on, no multi-factor authentication and no per-person admin accounts. Anyone who can read the server's environment has full control.
- **The audit trail is ordinary database rows.** Someone with database write access can alter it.
- **Encryption at rest** is whatever your database provider gives you. Model artifacts, logs and LLM prompts are stored unencrypted in PostgreSQL.
- **`sklearn.tree._tree.Tree` is trusted by default** after the bounds check above. The check covers the node and feature indices that skops names as the risk. It is my own validation, and it is not a proof that no crafted tree can misbehave. Remove the type from `MODELGATE_TRUSTED_TYPES` if you do not serve tree models.
- **Enabling pickle removes the artifact protections.** With `MODELGATE_ALLOW_PICKLE=true`, any deployer key can run arbitrary code on the server.
- **Prompt injection.** Text in a prompt or context can steer an LLM. The hallucination check does not detect that.
- **Guest keys let strangers spend your CPU.** Each guest upload runs an evaluation. The rationing bounds this and does not remove it. A guest can also upload a model file, and although skops and ONNX loading cannot run code, the parsers are still more exposed than with trusted uploaders. Run a public demo as its own instance.
- **The per-address guest limit trusts the proxy's forwarded address.** If the app is reachable without the proxy, a caller can fake it.
- **Explanations reveal more about a model than predictions do.** They make it easier to copy a model's behaviour. They need the `predict` permission, so anyone who can predict can also explain.
- **The sample model endpoint trains a model on the server.** It needs a deployer key and takes well under a second, but it is still work a key holder can trigger.
- **A/B rewards are trusted as reported.** Whoever holds a labeler key can tilt an experiment by reporting false rewards.
- **Model extraction and membership inference.** A client with enough queries can approximate a model. Rate limits slow this down and do not prevent it. Predictions include a confidence value, which makes extraction easier. Remove it from the response if that matters to you.
- **Without Redis, revocation takes up to 10 seconds** on other replicas (`MODELGATE_KEY_CACHE_TTL_S`). With Redis it is immediate (17 ms in my two-replica test).

## Reporting a problem

If you find a vulnerability, open a private security advisory on the GitHub repository instead of a public issue.
