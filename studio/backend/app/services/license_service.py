"""License detection and owner review state for imported sources."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings

LICENSE_FILENAMES = (
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "LICENCE",
    "LICENCE.md",
    "LICENCE.txt",
    "COPYING",
    "COPYING.md",
    "COPYING.txt",
    "LICENSE-MIT",
    "LICENSE-APACHE",
)

AUTO_APPROVED_SPDX = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "0BSD",
    "Unlicense",
    "CC0-1.0",
    "WTFPL",
}
REVIEW_REQUIRED_SPDX = {
    "MPL-2.0",
    "EPL-2.0",
    "CDDL-1.0",
    "Artistic-2.0",
    "LGPL-2.1",
    "LGPL-3.0",
    "GPL-2.0",
    "GPL-3.0",
    "AGPL-3.0",
    "BSL-1.0",
}

_SPDX_ALIASES = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache-2": "Apache-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "isc": "ISC",
    "mpl-2.0": "MPL-2.0",
    "gpl-2.0": "GPL-2.0",
    "gpl-3.0": "GPL-3.0",
    "lgpl-2.1": "LGPL-2.1",
    "lgpl-3.0": "LGPL-3.0",
    "agpl-3.0": "AGPL-3.0",
    "unlicense": "Unlicense",
    "cc0-1.0": "CC0-1.0",
    "0bsd": "0BSD",
    "wtfpl": "WTFPL",
    "epl-2.0": "EPL-2.0",
    "artistic-2.0": "Artistic-2.0",
}


@dataclass(frozen=True)
class LicenseDetection:
    name: str
    spdx: str | None
    status: str
    source: str
    source_path: str | None
    sha256: str | None
    auto: bool
    note: str


def _normalize_spdx(value: str) -> str | None:
    cleaned = value.strip().strip("()").strip()
    lowered = cleaned.lower()
    if lowered in _SPDX_ALIASES:
        return _SPDX_ALIASES[lowered]
    if " or " in lowered:
        parts = [_normalize_spdx(part) for part in re.split(r"\s+or\s+", cleaned, flags=re.IGNORECASE)]
        resolved = [part for part in parts if part]
        if resolved:
            return " OR ".join(resolved)
    return None


def _detect_from_text(text: str) -> tuple[str | None, str]:
    spdx_match = re.search(r"SPDX-License-Identifier:\s*([A-Za-z0-9.+\- ]+)", text)
    if spdx_match:
        identifier = _normalize_spdx(spdx_match.group(1).strip())
        if identifier:
            return identifier, f"SPDX identifier in text: {identifier}"

    lowered = re.sub(r"\s+", " ", text.lower())
    # The primary license normally appears at the top. Limiting copyleft
    # detection to the opening paragraphs avoids classifying permissive files
    # that merely mention historical GPL/PSF portions further down.
    head = lowered[:800]
    if "gnu affero general public license" in head:
        return "AGPL-3.0", "AGPL license text"
    if "gnu lesser general public license" in head or "gnu library general public license" in head:
        return "LGPL-3.0" if "version 3" in head else "LGPL-2.1", "LGPL license text"
    if "gnu general public license" in head:
        return "GPL-3.0" if "version 3" in head else "GPL-2.0", "GPL license text"
    if "mozilla public license" in head and "2.0" in head:
        return "MPL-2.0", "MPL 2.0 license text"
    if "apache license" in head and "version 2.0" in head:
        return "Apache-2.0", "Apache 2.0 license text"
    if "eclipse public license" in head and "2.0" in head:
        return "EPL-2.0", "EPL 2.0 license text"
    # PSF license files place a long authorship history before the agreement,
    # so this marker needs a wider window than the copyleft checks above.
    if "python software foundation license" in lowered[:6000] or "psf license agreement" in lowered[:6000]:
        return None, "PSF license text (not on the permissive allowlist)"
    if "permission is hereby granted, free of charge, to any person obtaining a copy" in lowered:
        return "MIT", "MIT license text"
    if "redistribution and use in source and binary forms" in lowered:
        if "neither the name of" in lowered:
            return "BSD-3-Clause", "BSD 3-clause license text"
        return "BSD-2-Clause", "BSD 2-clause license text"
    if (
        "permission to use, copy, modify, and/or distribute this software for any purpose" in lowered
        or "isc license" in lowered
    ):
        return "ISC", "ISC license text"
    if "this is free and unencumbered software released into the public domain" in lowered:
        return "Unlicense", "Unlicense text"
    if "cc0 1.0 universal" in lowered or "creative commons zero" in lowered:
        return "CC0-1.0", "CC0 1.0 text"
    if "do what the fuck you want to public license" in lowered:
        return "WTFPL", "WTFPL text"
    return None, "No recognized license text"


def _find_license_file(repo_path: Path) -> Path | None:
    entries = {entry.name.lower(): entry for entry in repo_path.iterdir() if entry.is_file()}
    for candidate in LICENSE_FILENAMES:
        found = entries.get(candidate.lower())
        if found is not None:
            return found
    for entry in repo_path.iterdir():
        if entry.is_file() and entry.name.lower().startswith(("license", "licence", "copying")):
            return entry
    return None


def _manifest_declared_license(repo_path: Path) -> tuple[str | None, str] | None:
    package = repo_path / "package.json"
    if package.is_file():
        try:
            data = json.loads(package.read_text(encoding="utf-8", errors="replace"))
            declared = data.get("license")
            if isinstance(declared, str):
                spdx = _normalize_spdx(declared)
                if spdx:
                    return spdx, "Declared in package.json"
        except (json.JSONDecodeError, OSError):
            pass
    for name in ("pyproject.toml", "Cargo.toml"):
        manifest = repo_path / name
        if not manifest.is_file():
            continue
        text = manifest.read_text(encoding="utf-8", errors="replace")
        match = re.search(
            r"(?im)^\s*license\s*=\s*(?:\{\s*text\s*=\s*)?[\"']([A-Za-z0-9.+\-]+)[\"']",
            text,
        )
        if match:
            spdx = _normalize_spdx(match.group(1))
            if spdx:
                return spdx, f"Declared in {name}"
    return None


def detect_license(repo_path: Path, settings: Settings, repository_id: str) -> LicenseDetection:
    license_file = _find_license_file(repo_path)
    if license_file is not None:
        raw = license_file.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        spdx, note = _detect_from_text(text)
        license_dir = settings.workspace_dir / "licenses"
        license_dir.mkdir(parents=True, exist_ok=True)
        stored = license_dir / f"{repository_id}.txt"
        stored.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if spdx is None:
            return LicenseDetection(
                name=license_file.name,
                spdx=None,
                status="pending",
                source=f"file:{license_file.name}",
                source_path=str(license_file.relative_to(repo_path)).replace("\\", "/"),
                sha256=digest,
                auto=False,
                note=f"{note}. Manual license review is required.",
            )
        status = "approved" if spdx in AUTO_APPROVED_SPDX else "pending"
        if status == "approved":
            lowered = text.lower()
            mixed_markers = (
                "python software foundation license",
                "psf license",
                "licensed under different licenses",
            )
            if any(marker in lowered for marker in mixed_markers):
                status = "pending"
                review_note = (
                    f"Recognized a permissive primary license ({spdx}) but the file also "
                    "contains mixed or differently licensed portions. Owner review is required "
                    "before the repository can be used."
                )
            else:
                review_note = f"Recognized {spdx} license text; covered by the permissive allowlist."
        else:
            review_note = (
                f"Recognized {spdx}. Copyleft/conditional licenses require explicit owner review before use."
            )
        return LicenseDetection(
            name=spdx,
            spdx=spdx,
            status=status,
            source=f"file:{license_file.name}",
            source_path=str(license_file.relative_to(repo_path)).replace("\\", "/"),
            sha256=digest,
            auto=status == "approved",
            note=f"{note}. {review_note}",
        )

    declared = _manifest_declared_license(repo_path)
    if declared is not None:
        spdx, note = declared
        return LicenseDetection(
            name=spdx,
            spdx=spdx,
            status="pending",
            source="manifest",
            source_path=None,
            sha256=None,
            auto=False,
            note=f"{note}. No license text found; owner review is required.",
        )
    return LicenseDetection(
        name="No license detected",
        spdx=None,
        status="pending",
        source="none",
        source_path=None,
        sha256=None,
        auto=False,
        note=(
            "No LICENSE/COPYING file or manifest license declaration was found. "
            "Treat the repository as all-rights-reserved until the owner reviews it."
        ),
    )


def classify_owner_decision(decision: str, note: str | None) -> tuple[str, str | None]:
    allowed = {"approved", "pending", "rejected"}
    if decision not in allowed:
        raise ValueError("License decision must be approved, pending, or rejected")
    if decision == "approved" and not (note or "").strip():
        raise ValueError("Approving a repository's license requires a written review note")
    return decision, (note or "").strip() or None