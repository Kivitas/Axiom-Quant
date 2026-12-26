"""``python -m axiom.app``: serve the app on 127.0.0.1 (local only). Static front end from axiom/app/static if present."""

from __future__ import annotations

import argparse
import logging

import uvicorn

from axiom.app.server import STATIC_DIR, create_app


def main() -> None:
    ap = argparse.ArgumentParser(description="AXIOM local app server")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--allowed-host", action="append", default=[], metavar="NAME",
                    help="extra Host name with full access (repeatable; also AXIOM_ALLOWED_HOSTS)")
    ap.add_argument("--webhook-host", action="append", default=[], metavar="NAME",
                    help="public tunnel name that may only post TradingView alerts (repeatable; also AXIOM_WEBHOOK_HOSTS)")
    ap.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    ns = ap.parse_args()
    logging.basicConfig(level=ns.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not (STATIC_DIR / "index.html").is_file():
        print(f"note: no front end at {STATIC_DIR}; only the JSON API is served")
    app = create_app(allowed_hosts=ns.allowed_host, webhook_hosts=ns.webhook_host, isolate=True)
    # proxy_headers off: X-Forwarded-* from a local client must not change what the request looks like
    # a computation in progress must not hold up Ctrl+C for minutes: after 5 s it is cancelled
    uvicorn.run(app, host="127.0.0.1", port=ns.port, log_level=ns.log_level, proxy_headers=False, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
