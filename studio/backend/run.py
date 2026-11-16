"""Local launcher for the NYXO Repository Training Studio backend."""

from __future__ import annotations

import os
import sys

import uvicorn

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def main() -> None:
    from app.config import get_settings

    settings = get_settings()
    host = settings.bind_host
    if host not in LOOPBACK_HOSTS and os.environ.get("NYXO_STUDIO_ALLOW_PUBLIC") != "1":
        raise SystemExit(
            f"Refusing to bind to {host}: the studio is designed for localhost use. "
            "Set NYXO_STUDIO_ALLOW_PUBLIC=1 to override deliberately."
        )
    print(
        f"Starting NYXO Repository Training Studio on http://{host}:{settings.bind_port}",
        file=sys.stderr,
    )
    uvicorn.run("app.main:app", host=host, port=settings.bind_port, log_level="info")


if __name__ == "__main__":
    main()