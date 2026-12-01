# NYXO-CODE — Thin-Language Acquisition Proposal

**Status: awaiting the owner's decision.** Nothing has been imported. Every
number below is measured, and the measurement is reproducible with the
scripts named in each section.

**Date:** 2026-12-01 · **Deliverable:** an English + coding model across the
fifteen declared priority languages.

---

## 1. The problem, measured

The corpus-v2 language-share measurement (1-in-60 sample, 11,537 records,
3,242,752 tokens, tokenised with the v3 vocabulary) puts PowerShell at
**0.022 %** of all tokens — 42,000 tokens in the entire corpus, about 92,000
seen per epoch. A repository scan over the 66 imported repositories (46,325
directories) found **36 `.ps1` files in total**. The language is not in the
data; it is barely represented in the sources.

| Language | Token share | Total tokens | Tokens seen per epoch |
|---|---|---|---|
| python | 39.93 % | 77.69 M | — |
| typescript | 14.30 % | 27.82 M | — |
| rust | 12.08 % | 23.51 M | — |
| go | 5.02 % | 9.76 M | — |
| javascript | 3.84 % | 7.46 M | — |
| java | 2.43 % | 4.73 M | — |
| cpp | 1.94 % | 3.77 M | — |
| php | 1.36 % | 2.65 M | — |
| bash | 1.33 % | 2.58 M | — |
| csharp | 1.29 % | 2.51 M | — |
| html | 1.19 % | 2.31 M | — |
| sql | 1.01 % | 1.96 M | — |
| css | 0.97 % | 1.89 M | 4.16 M |
| c | 0.52 % | 1.02 M | 2.24 M |
| **powershell** | **0.022 %** | **0.04 M** | **0.092 M** |

**Only two languages fall short** of a ~1 % floor, which is the smallest share
that gives a language a real chance at 2-3B scale: PowerShell (0.022 %) and C
(0.52 %). Everything else is at or above 0.97 %. Swift, at 1.16 %, has six
times more data than PowerShell and is not even a declared priority language.

Dropping the Hindi requirement does not touch this gap, and it makes it
*more* important: with no multilingual-instruction requirement, the
fifteen-language code coverage is the whole multilingual story.

---

## 2. What was done

**Discovery** — `scripts/discover_language_candidates.py` queries the GitHub
search API per language and licence and writes the results into
`configs/data/repository_candidates.json`. 136 candidates were discovered for
PowerShell, C, C#, PHP, SQL, CSS and HTML.

**Screening** — `scripts/screen_repositories.py` verifies each candidate's
**actual licence text at the pinned commit**, hashes it, and applies the
project allowlist (`0BSD`, `Apache-2.0`, `BSD-2/3-Clause`, `CC0-1.0`, `ISC`,
`MIT`, `Unlicense`, `WTFPL`). The GitHub API's own `license:` filter is only
a hint — it uses GitHub's licence detection, not this project's allowlist.

| Outcome | Repositories |
|---|---|
| **Approved** | **209** |
| Pending (licence text not recognised — ineligible for import) | 10 |
| Excluded (copyleft or conditional) | 2 |
| **Total screened** | **221** |

Approved by target language: PowerShell 18, PHP 23, C 36, C# 17, CSS 16,
HTML 11, SQL 7.

**Yield measurement** — `scripts/estimate_language_yield.py` combines two
measurements: the bytes of each file extension in each repository (from the
GitHub trees API, so no repository is cloned) and the characters per token of
that language under the project's own v1 tokenizer (measured on the files
already on disk).

Measured characters per token, v1 tokenizer:

| Language | Chars/token | Language | Chars/token |
|---|---|---|---|
| PowerShell | 3.4846 | PHP | 2.7158 |
| C# | 4.4260 | SQL | 3.4057 |
| C | 3.1685 | CSS | 2.7105 |

Measured yield of the approved repositories:

| Language | Repos measured | Files | Code | Estimated tokens |
|---|---|---|---|---|
| PowerShell | 18 | 2,576 | 18.41 MB | **~5,283,372** |
| C# | 6 | 19,590 | 151.70 MB | ~34,275,616 |
| C | 36 | 61,623 | 2,540.58 MB | ~801,824,134 |

The PHP, SQL, CSS and HTML repositories were not measured: the GitHub core API
allowance (60 requests per hour, unauthenticated) ran out during the sweep.
They are not needed for the decision — those languages are already above the
1 % floor — and the measurement can be completed after the allowance resets.

---

## 3. The disk problem, and why the obvious import is wrong

Importing every approved candidate would need **~21.7 GB packed, ~54 GB of
checkout**, against **9.55 GB free**. It also would not buy what it looks
like it buys: the GitHub `language:` filter finds repositories whose *primary*
language is X, not repositories that *contain* X. The single largest approved
candidate is a 3.7 GB **wordlist** with no PHP in it at all, and the largest
C candidate is a 1.6 GB repository whose average file is 860 KB — data blobs,
not code.

The selection criterion is therefore **useful tokens per megabyte of
checkout**, with repositories whose average target file exceeds 120 KB
excluded as blobs.

---

## 4. The proposed selection

18 repositories, **~1.45 GB of checkout**, buying **~12.5 M tokens**:

| Repository | Language | Code | Disk | Estimated tokens | Licence |
|---|---|---|---|---|---|
| iovisor/bcc | C | 21.80 MB | 58.5 MB | 6,879,414 | Apache-2.0 |
| farag2/Sophia-Script-for-Windows | PowerShell | 5.93 MB | 574.0 MB | 1,701,921 | MIT |
| silverhack/monkey365 | PowerShell | 4.32 MB | 112.0 MB | 1,239,759 | Apache-2.0 |
| antirez/disque | C | 2.34 MB | 6.1 MB | 737,105 | BSD-3-Clause |
| ChrisTitusTech/winutil | PowerShell | 1.33 MB | 48.4 MB | 381,218 | MIT |
| raphire/Win11Debloat | PowerShell | 1.10 MB | 9.7 MB | 316,353 | MIT |
| actions/runner-images | PowerShell | 0.79 MB | 41.4 MB | 226,282 | MIT |
| dfinke/ImportExcel | PowerShell | 0.77 MB | 189.6 MB | 220,398 | Apache-2.0 |
| chocolatey-community/boxstarter | PowerShell | 0.61 MB | 25.0 MB | 175,475 | Apache-2.0 |
| SpotX-Official/SpotX | PowerShell | 0.37 MB | 62.6 MB | 106,188 | MIT |
| dahlbyk/posh-git | PowerShell | 0.28 MB | 7.2 MB | 80,455 | MIT |
| chocolatey-archive/chocolatey | PowerShell | 0.26 MB | 55.7 MB | 75,771 | Apache-2.0 |
| DarkCodersSc/PowerRemoteDesktop | PowerShell | 0.21 MB | 60.2 MB | 59,236 | Apache-2.0 |
| cmderdev/cmder | PowerShell | 0.10 MB | 9.5 MB | 28,617 | MIT |
| mandiant/FLARE-VM | PowerShell | 0.08 MB | 38.5 MB | 23,554 | Apache-2.0 |

### What it buys

| Language | Today | After the import | Share of a 180 M-token corpus |
|---|---|---|---|
| **PowerShell** | 39,600 tokens (0.02 %) | **4,890,634** | **0.02 % → 2.72 %** |
| **C** | 943,200 tokens (0.52 %) | **8,559,719** | **0.52 % → 4.76 %** |

PowerShell goes from **absent to 2.7 %** — a 123-fold increase, and from
"cannot be learned" to "a language with a real share of the mix". C goes from
under the floor to comfortably above it.

### Two caveats, stated rather than hidden

* **These are estimates.** They count bytes and apply a measured
  chars-per-token ratio; they do not model the corpus builder's own filters
  (tree-sitter extraction, contamination screening, near-duplicate removal), so
  the realised yield will be lower.
* **The high-density core is stronger than the tail.** The first ten
  repositories give ~3.3 M PowerShell tokens for ~700 MB; the remaining five
  add 1.5 M tokens for ~750 MB, and three of them (`javaht/claude-desktop-zh-cn`,
  `zhaoxuya520/reverse-skill`, `yerongai/office-tool`) are marginal projects
  that the greedy selection picked only because it was filling a target.
  A stricter selection of the ten highest-density repositories is a defensible
  alternative.

### Not included, and why

* `PowerShell/PowerShell` and `dotnet/aspnetcore` were discovered as C#
  candidates, so their **`.ps1` files were never measured**. The canonical
  PowerShell repository in the world is in this list, and its PowerShell
  content has not been counted yet. Measuring it needs one API call after the
  allowance resets.
* `Azure/azure-powershell`, `microsoft/terminal` and `PowerShell/PSReadLine`
  were excluded from discovery by a deliberate filter against very large
  monorepos. `azure-powershell` is the largest `.ps1` corpus in existence, and
  it was excluded for disk reasons before its yield was known.
* `danielmiessler/seclists` (3.7 GB wordlist) and similar repositories are
  excluded by the blob rule.

---

## 5. The plan, and what it costs

The work is **additive and CPU-bound**, and it can run entirely while the GPU
is training the 132M pilot — no GPU time is spent on it.

1. **Import** the selected repositories into `studio/workspace/repos`
   (~1.45 GB of disk; the pilot's own checkpoints need ~5.2 GB and the free
   space is 9.55 GB, so the budget fits with headroom).
2. **Build corpus v3** — corpus v1's records plus the new repositories, with
   the near-duplicate and contamination re-screening applied (corpus v2's
   re-screening, which corpus v1 never received), English-only, under the
   **same v1 tokenizer**. Because the tokenizer does not change, **the
   pilot's checkpoints stay loadable** and the pilot is unaffected.
3. **Build the v3 token cache** on CPU.
4. The improved corpus is then what the next scale step trains on.

The owner-approval gate is on **starting a training run on the new corpus**,
which is a change of data and mixture. The import and the corpus build
themselves change nothing that is currently in use.

---

## 6. The disk constraint on the import

The import cannot be sized against "free disk" alone, because the trainer
writes checkpoints into the same space and refuses to write below a floor.

| Quantity | Value |
|---|---|
| Free disk now | 6.98 GB |
| v5 run directory (8 weight files + 2 optimiser files) | 5.21 GB |
| Parked v3 branch directory | 3.89 GB (of which **2.42 GB is optimiser state**) |
| One checkpoint pair written by the trainer | 1.54 GB |
| Trainer floor (`--min-free-disk`) | 4 GB |

The trainer's disk is at its steady state, and each checkpoint cycle dips by
1.54 GB before the pruning gives the space back: **free space oscillates
between 6.98 GB and 5.44 GB.** Importing the full 1.45 GB set would move that
oscillation to 5.53 GB → 3.99 GB, which dips **below the trainer's 4 GB
floor**. The trainer would then refuse to write a checkpoint and the run
would stall — not corrupt, but stop.

Three ways out, in order of preference:

1. **Import the 10 highest-density repositories** (~0.7 GB). The oscillation
   becomes 6.28 GB → 4.74 GB, which clears the floor. PowerShell still goes
   from 0.02 % to about 1.9 %.
2. **Release the parked v3 branch's optimiser state** (2.42 GB). It is not
   needed for resume — that branch is parked and will never be trained again
   — and releasing it restores roughly 9.4 GB of free space, which makes the
   full set safe. The v3 **weights** stay on disk; only the Adam moments for
   a branch that will never be resumed go.
3. Import the full set and accept a stalled run. Not acceptable.

---

## 7. The decision

| Option | What happens | Disk | Safe against the 4 GB floor |
|---|---|---|---|
| **A. Import the 18-repository set** | PowerShell 0.02 % → 2.7 %, C 0.52 % → 4.8 % | 1.45 GB | only with option 2 below |
| **B. Import the 10 highest-density repositories only** | PowerShell 0.02 % → ~1.9 %, C above the floor | ~0.7 GB | **yes, on its own** |
| **C. Defer** | The corpus stays as it is; PowerShell stays effectively absent | 0 GB | yes |

**Recommendation: A plus the v3 optimiser release, or B on its own.** A buys
1.5 M more PowerShell tokens than B for another 0.75 GB; B is the choice if
the v3 optimiser state is to stay untouched.

Two related items are still open and are *not* part of this proposal:

* the **OS-level auto-resume launcher** — written, dry-run verified, pointed
  at the v5 run, and **not installed** because it needs an explicit yes;
* the **remaining yield measurements** for PHP, SQL, CSS and HTML, and the
  two PowerShell repositories above, which need the GitHub API allowance to
  reset. The GitHub core allowance is 60 requests per hour and unauthenticated;
  the sweep that produced §2 hit it after 60 repositories, so the PHP, SQL,
  CSS and HTML figures are **not measured yet** and no number is claimed for
  them.
