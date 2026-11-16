"""FastAPI application for the NYXO Repository Training Studio."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api import (
    checkpoints,
    datasets,
    evaluation,
    logs,
    overview,
    repositories,
    settings as settings_api,
    tokenizer,
    training,
)
from .config import get_settings
from .db import init_db
from .services.ingestion import recover_interrupted_imports
from .services.jobs import get_runner, shutdown_runner

FRONTEND_DIST = get_settings().studio_root / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    init_db()
    runner = get_runner()
    runner.start()
    runner.mark_stale_jobs()
    recover_interrupted_imports()
    yield
    shutdown_runner()


app = FastAPI(
    title="NYXO Repository Training Studio",
    version="1.0.0",
    description=(
        "Locally hosted studio for licensed repository ingestion, dataset "
        "construction, tokenizer analysis, NYXO training, and evaluation."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(overview.router)
app.include_router(repositories.router)
app.include_router(datasets.router)
app.include_router(tokenizer.router)
app.include_router(training.router)
app.include_router(evaluation.router)
app.include_router(checkpoints.router)
app.include_router(logs.router)
app.include_router(settings_api.router)


@app.get("/api/health")
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "studio": "NYXO Repository Training Studio",
        "nyxo_root": str(settings.nyxo_root),
        "workspace_dir": str(settings.workspace_dir),
    }


if FRONTEND_DIST.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=FRONTEND_DIST, html=True),
        name="frontend",
    )