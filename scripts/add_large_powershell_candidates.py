"""Add the large PowerShell repositories to the candidate manifest.

These three were excluded from discovery by a deliberate filter against very
large monorepos, because their **disk** cost was unknown at the time. Their
**yield** was never measured, and the yield is what decides whether the disk
is worth spending:

* ``Azure/azure-powershell`` is the largest collection of ``.ps1`` files in
  existence - thousands of modules.
* ``microsoft/terminal`` carries PowerShell build and packaging scripts.
* ``PowerShell/PSReadLine`` is a mature PowerShell module.

They are added as **candidates**, not as imports. The screener will verify
their licence text at the pinned commit exactly like every other candidate,
and nothing is downloaded until the owner approves the import.

``PowerShell/PowerShell`` is already in the manifest as a C# candidate. It is
the canonical PowerShell repository in the world, so it is added a second time
under the PowerShell tag: the manifest is keyed by URL for screening, but the
yield estimator buckets a repository's files by extension, so the second tag
only changes which extensions are measured for it.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"C:\Users\Antplay\NYXO-CODE")
CANDIDATES = ROOT / "configs" / "data" / "repository_candidates.json"

ADDITIONS = [
    (
        "https://github.com/Azure/azure-powershell",
        "powershell_backend",
        "PowerShell coverage: the largest .ps1 corpus in existence (thousands of "
        "modules). Its disk cost is large, so its yield is measured before any "
        "decision to spend it.",
        "PowerShell",
    ),
    (
        "https://github.com/microsoft/terminal",
        "powershell_backend",
        "PowerShell coverage: the Windows Terminal build and packaging scripts.",
        "PowerShell",
    ),
    (
        "https://github.com/PowerShell/PSReadLine",
        "powershell_backend",
        "PowerShell coverage: a mature, real-world PowerShell module.",
        "PowerShell",
    ),
    (
        "https://github.com/PowerShell/PowerShell",
        "powershell_backend",
        "PowerShell coverage: the PowerShell engine's own .ps1 files. The "
        "repository is already a candidate as a C# source; this second tag "
        "records that its PowerShell content is wanted as well.",
        "PowerShell",
    ),
]


def main() -> int:
    manifest = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    discovered = manifest.setdefault("discovered", [])
    known = {
        item["url"].rstrip("/").lower()
        for item in manifest.get("named", []) + discovered
    }
    added = 0
    for url, category, rationale, language in ADDITIONS:
        key = url.rstrip("/").lower()
        if key in known:
            # Already present under another language tag: record the extra
            # language on the existing entry instead of duplicating the URL,
            # because the screener keys its register by URL.
            for item in discovered:
                if item["url"].rstrip("/").lower() == key:
                    languages = item.get("languages") or [item.get("language")]
                    if language not in languages:
                        languages.append(language)
                        item["languages"] = languages
                        print(f"extended {key} with {language}")
                    break
            continue
        discovered.append(
            {
                "url": url,
                "category": category,
                "rationale": rationale,
                "language": language,
                "languages": [language],
                "origin": "discovered",
            }
        )
        known.add(key)
        added += 1
        print(f"added {key} ({language})")

    manifest["discovered_updated_at"] = datetime.now(timezone.utc).isoformat()
    CANDIDATES.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"added {added} new candidates; manifest now has {len(discovered)} discovered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
