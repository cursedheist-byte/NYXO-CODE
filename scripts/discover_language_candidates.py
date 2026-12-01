"""Discover candidate repositories for the languages the corpus covers thinly.

The corpus-v2 language-share measurement put PowerShell at 0.022 % of all
tokens (42,000 tokens in the whole corpus, about 92,000 seen per epoch) and C
at 0.524 %. A declared priority language that thin cannot be learned by a
2-3B model, so the corpus needs more of it.

This script only **discovers** candidates. It asks the GitHub search API for
repositories in a given language under a permissive licence, and writes them
into the candidate manifest that ``scripts/screen_repositories.py`` verifies.
The search API's own ``license:`` filter is only a hint - it uses GitHub's
licence detection, which is not the project's allowlist. The screener fetches
the actual licence text at the pinned commit and applies the Studio
allowlist, so a candidate that passes the API filter can still be excluded,
and that is the correct outcome.

No repository is cloned here.

Usage::

    .venv/Scripts/python.exe scripts/discover_language_candidates.py
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "configs" / "data" / "repository_candidates.json"
SCREENING = ROOT / "studio" / "workspace" / "license_screen" / "screening.json"

#: The languages whose corpus share is too thin to learn, with the licences
#: worth looking at. The order is the priority order: PowerShell first,
#: because at 0.022 % of tokens it is effectively absent.
TARGETS = [
    ("PowerShell", ["mit", "apache-2.0"], "powershell_backend"),
    ("C", ["mit", "bsd-3-clause", "apache-2.0", "isc"], "systems_backend"),
    ("C#", ["mit", "apache-2.0"], "csharp_backend"),
    ("PHP", ["mit", "apache-2.0"], "php_backend"),
    ("SQL", ["apache-2.0", "mit"], "sql_backend"),
    ("CSS", ["mit", "apache-2.0"], "frontend_backend"),
    ("HTML", ["mit", "apache-2.0"], "frontend_backend"),
]

#: Repositories that are large but mostly not the language being searched for.
#: GitHub's ``language:`` filter is a statistic, not a guarantee.
SKIP_OWNERS = {"microsoft", "github", "google", "facebook", "aws", "Azure"}

MIN_SIZE_KB = 2000
PER_QUERY = 12
DELAY_SECONDS = 7.0
API = "https://api.github.com/search/repositories"


def search(language: str, licence: str) -> list[dict]:
    query = f"language:{language} license:{licence} stars:>20"
    url = (
        f"{API}?q={urllib.parse.quote(query)}"
        f"&sort=stars&order=desc&per_page={PER_QUERY}"
    )
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "nyxo-code-corpus-builder",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        print(f"    search failed ({error.code}) for {query}", flush=True)
        return []
    except Exception as error:  # pragma: no cover - network diagnostics only
        print(f"    search failed ({error}) for {query}", flush=True)
        return []
    return payload.get("items", [])


def main() -> int:
    manifest = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    known = {
        item["url"].rstrip("/").removesuffix(".git").lower()
        for item in manifest.get("named", []) + manifest.get("discovered", [])
    }
    if SCREENING.is_file():
        register = json.loads(SCREENING.read_text(encoding="utf-8"))
        known |= {
            item["url"].rstrip("/").removesuffix(".git").lower()
            for item in register.get("results", [])
        }

    discovered: list[dict] = []
    seen: set[str] = set()
    for language, licences, category in TARGETS:
        print(f"== {language}", flush=True)
        for licence in licences:
            items = search(language, licence)
            print(f"   {licence}: {len(items)} results", flush=True)
            for item in items:
                full_name = item["full_name"]
                url = item["html_url"].rstrip("/").removesuffix(".git").lower()
                owner = full_name.split("/")[0].lower()
                if owner in SKIP_OWNERS:
                    continue
                if item.get("size", 0) < MIN_SIZE_KB:
                    continue
                if url in known or url in seen:
                    continue
                seen.add(url)
                discovered.append(
                    {
                        "url": item["html_url"],
                        "category": category,
                        "rationale": (
                            f"Discovered for {language} coverage: {full_name} "
                            f"({item.get('size', 0)} KB, {item.get('stargazers_count', 0)} stars, "
                            f"{item.get('language')}, API-reported licence "
                            f"{(item.get('license') or {}).get('spdx_id')}). "
                            "Licence still to be verified from the licence text at the "
                            "pinned commit by the screener."
                        ),
                        "language": language,
                        "api_license": (item.get("license") or {}).get("spdx_id"),
                        "api_size_kb": item.get("size", 0),
                        "api_stars": item.get("stargazers_count", 0),
                        "default_branch": item.get("default_branch", "main"),
                    }
                )
            time.sleep(DELAY_SECONDS)

    manifest.setdefault("discovered", [])
    manifest["discovered"].extend(discovered)
    manifest["discovered_updated_at"] = datetime.now(timezone.utc).isoformat()
    CANDIDATES.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    by_language: dict[str, int] = {}
    for item in discovered:
        by_language[item["language"]] = by_language.get(item["language"], 0) + 1
    print("\nnew candidates:", len(discovered))
    print("by language:", json.dumps(by_language, indent=2))
    print(f"written {CANDIDATES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
