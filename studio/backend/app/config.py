"""Studio configuration with configurable project paths and resource limits."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any


STUDIO_ROOT = Path(__file__).resolve().parents[2]
NYXO_ROOT_DEFAULT = STUDIO_ROOT.parent
CONFIG_PATH_DEFAULT = STUDIO_ROOT / "config" / "studio.json"


def _insert_nyxo_path(root: Path) -> None:
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)


@dataclass(frozen=True)
class Limits:
    max_repository_mb: int = 300
    max_file_kb: int = 512
    max_files_per_repository: int = 20000
    max_sample_chars: int = 4000
    max_total_samples: int = 200000
    clone_timeout_seconds: int = 900
    processing_timeout_seconds: int = 1800
    max_concurrent_jobs: int = 2
    max_concurrent_clones: int = 1
    max_concurrent_inspections: int = 2
    max_concurrent_processing: int = 2
    max_processing_storage_mb: int = 4096
    max_directory_depth: int = 32
    retry_limit: int = 2
    auto_retry: bool = False
    min_free_disk_gb: float = 5.0
    vram_stop_percent: float = 94.0
    ram_stop_percent: float = 92.0

    def validate(self) -> None:
        if not 1 <= self.max_repository_mb <= 4096:
            raise ValueError("max_repository_mb must be between 1 and 4096")
        if not 16 <= self.max_file_kb <= 16384:
            raise ValueError("max_file_kb must be between 16 and 16384")
        if not 1 <= self.max_files_per_repository <= 200000:
            raise ValueError("max_files_per_repository is out of range")
        if not 200 <= self.max_sample_chars <= 100000:
            raise ValueError("max_sample_chars must be between 200 and 100000")
        if not 1 <= self.max_total_samples <= 2000000:
            raise ValueError("max_total_samples must be between 1 and 2000000")
        if not 30 <= self.clone_timeout_seconds <= 7200:
            raise ValueError("clone_timeout_seconds must be between 30 and 7200")
        if not 60 <= self.processing_timeout_seconds <= 14400:
            raise ValueError("processing_timeout_seconds must be between 60 and 14400")
        if not 1 <= self.max_concurrent_jobs <= 8:
            raise ValueError("max_concurrent_jobs must be between 1 and 8")
        if not 1 <= self.max_concurrent_clones <= 8:
            raise ValueError("max_concurrent_clones must be between 1 and 8")
        if not 1 <= self.max_concurrent_inspections <= 8:
            raise ValueError("max_concurrent_inspections must be between 1 and 8")
        if not 1 <= self.max_concurrent_processing <= 8:
            raise ValueError("max_concurrent_processing must be between 1 and 8")
        if not 64 <= self.max_processing_storage_mb <= 102400:
            raise ValueError("max_processing_storage_mb must be between 64 and 102400")
        if not 1 <= self.max_directory_depth <= 256:
            raise ValueError("max_directory_depth must be between 1 and 256")
        if not 0 <= self.retry_limit <= 5:
            raise ValueError("retry_limit must be between 0 and 5")
        if not 0 <= self.min_free_disk_gb <= 1000:
            raise ValueError("min_free_disk_gb is out of range")
        if not 50 <= self.vram_stop_percent <= 100:
            raise ValueError("vram_stop_percent must be between 50 and 100")
        if not 50 <= self.ram_stop_percent <= 100:
            raise ValueError("ram_stop_percent must be between 50 and 100")


@dataclass(frozen=True)
class ProcessingSettings:
    min_file_bytes: int = 40
    minified_line_length: int = 300
    near_duplicate_threshold: float = 0.90
    keep_tests: bool = True
    keep_docs: bool = True
    max_line_chars: int = 2000
    exclude_globs: tuple[str, ...] = (
        "node_modules",
        "bower_components",
        "jspm_packages",
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "virtualenv",
        "vendor",
        "third_party",
        "dist",
        "build",
        "target",
        "out",
        ".next",
        ".nuxt",
        ".svelte-kit",
        ".angular",
        ".gradle",
        ".mvn",
        "coverage",
        ".coverage",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".cache",
        ".idea",
        ".vscode",
        "Pods",
        "logs",
        "tmp",
        "generated",
        "gen",
    )
    exclude_suffixes: tuple[str, ...] = (
        ".min.js",
        ".min.css",
        ".bundle.js",
        ".chunk.js",
        ".map",
        ".lock",
        ".svg",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".mp4",
        ".mp3",
        ".zip",
        ".tar",
        ".gz",
        ".7z",
        ".pdf",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".pyc",
        ".pyo",
        ".class",
        ".jar",
        ".war",
        ".bin",
        ".onnx",
        ".pt",
        ".pth",
        ".safetensors",
        ".parquet",
        ".arrow",
    )
    sensitive_filenames: tuple[str, ...] = (
        ".env",
        ".env.local",
        ".env.production",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "credentials",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "terraform.tfstate",
    )
    sensitive_suffixes: tuple[str, ...] = (
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".keystore",
        ".jks",
    )

    def validate(self) -> None:
        if self.min_file_bytes < 1:
            raise ValueError("min_file_bytes must be positive")
        if self.minified_line_length < 80:
            raise ValueError("minified_line_length must be at least 80")
        if not 0.5 <= self.near_duplicate_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold must be in [0.5, 1]")
        if self.max_line_chars < 200:
            raise ValueError("max_line_chars must be at least 200")


@dataclass(frozen=True)
class TrainingSettings:
    default_model_config: str = "configs/model/phase5a_5m.json"
    default_tokenizer_artifact: str = "configs/tokenizer/phase2_byte_level_bpe_v0_1"
    require_frozen_dataset: bool = True
    protected_checkpoints: tuple[str, ...] = ("checkpoints/phase3_reference_model.pt",)
    monitor_interval_seconds: float = 2.0
    stop_on_resource_threshold: bool = True


@dataclass(frozen=True)
class EvaluationSettings:
    fixtures_dir: str = "studio/eval/fixtures"
    promotion_max_loss_regression: float = 0.02
    max_new_tokens: int = 32


@dataclass(frozen=True)
class Settings:
    nyxo_root: Path
    studio_root: Path
    workspace_dir: Path
    database_path: Path
    bind_host: str = "127.0.0.1"
    bind_port: int = 8000
    allow_local_imports: bool = False
    local_import_root: Path | None = None
    limits: Limits = field(default_factory=Limits)
    processing: ProcessingSettings = field(default_factory=ProcessingSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)

    def resolve(self, relative: str | Path) -> Path:
        path = Path(relative)
        if path.is_absolute():
            return path
        return (self.nyxo_root / path).resolve()

    def ensure_directories(self) -> None:
        for relative in ("repos", "datasets", "runs", "licenses", "tmp", "fixtures", "tokenizer_candidates", "inbox"):
            (self.workspace_dir / relative).mkdir(parents=True, exist_ok=True)

    def public_dict(self) -> dict[str, Any]:
        return {
            "nyxo_root": str(self.nyxo_root),
            "workspace_dir": str(self.workspace_dir),
            "database_path": str(self.database_path),
            "bind_host": self.bind_host,
            "bind_port": self.bind_port,
            "allow_local_imports": self.allow_local_imports,
            "limits": asdict(self.limits),
            "processing": {
                **asdict(self.processing),
                "exclude_globs": list(self.processing.exclude_globs),
                "exclude_suffixes": list(self.processing.exclude_suffixes),
                "sensitive_filenames": list(self.processing.sensitive_filenames),
                "sensitive_suffixes": list(self.processing.sensitive_suffixes),
            },
            "training": {
                **asdict(self.training),
                "protected_checkpoints": list(self.training.protected_checkpoints),
            },
            "evaluation": asdict(self.evaluation),
        }

    def save(self, path: Path | None = None) -> Path:
        config_path = path or Path(os.environ.get("NYXO_STUDIO_CONFIG", CONFIG_PATH_DEFAULT))
        payload = self.public_dict()
        payload["nyxo_root"] = str(self.nyxo_root)
        payload["workspace_dir"] = str(self.workspace_dir)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return config_path


def _defaults() -> Settings:
    nyxo_root = Path(os.environ.get("NYXO_ROOT", NYXO_ROOT_DEFAULT)).resolve()
    studio_root = nyxo_root / "studio"
    workspace = Path(os.environ.get("NYXO_STUDIO_WORKSPACE", studio_root / "workspace")).resolve()
    return Settings(
        nyxo_root=nyxo_root,
        studio_root=studio_root,
        workspace_dir=workspace,
        database_path=workspace / "studio.db",
        allow_local_imports=os.environ.get("NYXO_STUDIO_ALLOW_LOCAL_IMPORTS", "0") == "1",
        local_import_root=(workspace / "fixtures").resolve(),
    )


def load_settings(config_path: Path | None = None) -> Settings:
    path = config_path or Path(os.environ.get("NYXO_STUDIO_CONFIG", CONFIG_PATH_DEFAULT))
    defaults = _defaults()
    payload: dict[str, Any] = {}
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    nyxo_root = Path(payload.get("nyxo_root", defaults.nyxo_root)).resolve()
    studio_root = Path(payload.get("studio_root", nyxo_root / "studio")).resolve()
    workspace = Path(payload.get("workspace_dir", defaults.workspace_dir))
    if not workspace.is_absolute():
        workspace = (nyxo_root / workspace).resolve()
    database = Path(payload.get("database_path", workspace / "studio.db"))
    if not database.is_absolute():
        database = (workspace / database).resolve()
    limits = replace(Limits(), **payload.get("limits", {}))
    processing_values = dict(payload.get("processing", {}))
    for key in ("exclude_globs", "exclude_suffixes", "sensitive_filenames", "sensitive_suffixes"):
        if key in processing_values:
            processing_values[key] = tuple(processing_values[key])
    processing = replace(ProcessingSettings(), **processing_values)
    training_values = dict(payload.get("training", {}))
    if "protected_checkpoints" in training_values:
        training_values["protected_checkpoints"] = tuple(training_values["protected_checkpoints"])
    training = replace(TrainingSettings(), **training_values)
    evaluation = replace(EvaluationSettings(), **payload.get("evaluation", {}))
    settings = Settings(
        nyxo_root=nyxo_root,
        studio_root=studio_root,
        workspace_dir=workspace,
        database_path=database,
        bind_host=str(payload.get("bind_host", "127.0.0.1")),
        bind_port=int(payload.get("bind_port", 8000)),
        allow_local_imports=bool(payload.get("allow_local_imports", defaults.allow_local_imports)),
        local_import_root=Path(payload.get("local_import_root", workspace / "fixtures")).resolve(),
        limits=limits,
        processing=processing,
        training=training,
        evaluation=evaluation,
    )
    limits.validate()
    processing.validate()
    _insert_nyxo_path(settings.nyxo_root)
    return settings


_settings = load_settings()


def get_settings() -> Settings:
    return _settings


def update_settings(
    *,
    limits: Limits | None = None,
    processing: ProcessingSettings | None = None,
    training: TrainingSettings | None = None,
    evaluation: EvaluationSettings | None = None,
    allow_local_imports: bool | None = None,
) -> Settings:
    global _settings
    _settings = replace(
        _settings,
        limits=limits or _settings.limits,
        processing=processing or _settings.processing,
        training=training or _settings.training,
        evaluation=evaluation or _settings.evaluation,
        allow_local_imports=(
            _settings.allow_local_imports if allow_local_imports is None else allow_local_imports
        ),
    )
    _settings.limits.validate()
    _settings.processing.validate()
    _settings.ensure_directories()
    _settings.save()
    return _settings
