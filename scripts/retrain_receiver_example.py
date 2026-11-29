"""A minimal receiver for the retraining webhook. Start from this and replace `start_training`.

    export MODELGATE_RETRAIN_WEBHOOK_SECRET=some-shared-secret
    python scripts/retrain_receiver_example.py            # listens on port 9100

and on the modelgate server:

    MODELGATE_RETRAIN_WEBHOOK_URL=http://<this-host>:9100/retrain
    MODELGATE_RETRAIN_WEBHOOK_SECRET=some-shared-secret

A real receiver would start a training job (a CI workflow, a queue message, a cron trigger),
and that job would finish by registering the new model with modelgate and promoting it to
shadow or canary. This example only checks the signature and prints what arrived.
"""

from __future__ import annotations

import hashlib
import hmac
import http.server
import json
import os

SECRET = os.environ.get("MODELGATE_RETRAIN_WEBHOOK_SECRET", "")


def start_training(event: dict) -> None:
    print(f"retraining requested for {event['model']} v{event['version']} because of {event['reason']}")
    print(json.dumps(event["detail"], indent=2))


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("content-length", 0)))
        if SECRET:
            expected = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected, self.headers.get("X-Modelgate-Signature", "")):
                self.send_response(401)  # not from our modelgate server
                self.end_headers()
                return
        start_training(json.loads(body))
        self.send_response(202)
        self.end_headers()


if __name__ == "__main__":
    if not SECRET:
        print("warning: no MODELGATE_RETRAIN_WEBHOOK_SECRET set, accepting unsigned calls")
    http.server.HTTPServer(("0.0.0.0", 9100), Handler).serve_forever()
