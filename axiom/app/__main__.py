"""``python -m axiom.app``: serve the app on 127.0.0.1 (local only). Static front end from axiom/app/static if present."""

from __future__ import annotations

import argparse

import uvicorn

from axiom.app.server import STATIC_DIR, create_app


def main() -> None:
    ap = argparse.ArgumentParser(description="AXIOM local app server")
    ap.add_argument("--port", type=int, default=8765)
    ns = ap.parse_args()
    if not (STATIC_DIR / "index.html").is_file():
        print(f"note: no front end at {STATIC_DIR}; only the JSON API is served")
    uvicorn.run(create_app(), host="127.0.0.1", port=ns.port, log_level="info")


if __name__ == "__main__":
    main()
