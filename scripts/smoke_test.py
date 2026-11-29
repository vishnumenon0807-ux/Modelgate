"""Check a deployed server from the outside. Changes nothing on the server.

    python scripts/smoke_test.py --url https://your-host.example --api-key YOUR_ADMIN_KEY

Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import os
import sys

import httpx


def main(url: str, api_key: str) -> int:
    failures = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {label}{'  ' + detail if detail and not ok else ''}")

    with httpx.Client(base_url=url, timeout=90, follow_redirects=False) as client:
        health = client.get("/healthz")
        check("server is up", health.status_code == 200, health.text[:200])
        check("database is reachable", client.get("/readyz").status_code == 200)
        local = any(host in url for host in ("://localhost", "://127.0.0.1"))
        if local:
            print("SKIP  served over HTTPS (local address)")
        else:
            check(
                "served over HTTPS",
                url.startswith("https://"),
                "put a TLS proxy in front, see docs/DEPLOY.md",
            )
        check("API refuses requests without a key", client.get("/v1/models").status_code == 401)
        check(
            "API refuses a wrong key",
            client.get("/v1/models", headers={"X-API-Key": "mg_wrong"}).status_code == 401,
        )
        check("metrics are not public", client.get("/metrics").status_code in (401, 404))
        check("key management is not public", client.get("/v1/admin/keys").status_code == 401)
        authed = client.get("/v1/models", headers={"X-API-Key": api_key})
        check("admin key is accepted", authed.status_code == 200, authed.text[:200])
        check("security headers are set", health.headers.get("x-content-type-options") == "nosniff")
        if url.startswith("https://"):
            check("HSTS header is set", "strict-transport-security" in authed.headers)
        if authed.status_code == 200:
            models = authed.json()["models"]
            live = {n: [v["version"] for v in vs if v["stage"] == "production"] for n, vs in models.items()}
            print(f"      models in production: {live or 'none yet'}")
    print("all checks passed" if not failures else f"{failures} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--api-key", default=os.getenv("MODELGATE_ADMIN_KEY"), help="defaults to $MODELGATE_ADMIN_KEY"
    )
    args = parser.parse_args()
    if not args.api_key:
        raise SystemExit("pass --api-key or set MODELGATE_ADMIN_KEY")
    sys.exit(main(args.url.rstrip("/"), args.api_key))
