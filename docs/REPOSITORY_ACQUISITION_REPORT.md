# Repository Acquisition Report

**Project:** NYXO-CODE
**Acquisition completed:** 2026-11-05
**Scope:** the 60 selected repositories (54 new imports + 6 reused sources) from
the 85-candidate discovery round.

---

## 1. Method

- Selection is recorded in `configs/data/repository_selection.json`.
- Every selected repository has a pinned commit SHA and license evidence from
  the screening round (`studio/workspace/license_screen/screening.json`).
- Clones are shallow and isolated:
  `git -c core.longpaths=true clone --depth 1 --single-branch --no-tags --no-recurse-submodules --quiet`.
- Each clone lives under `studio/workspace/repos/<repository_id>/repo`; original
  sources are never modified.
- No repository setup script was executed and no dependency installation was
  run from imported code.
- Import jobs ran through the Studio queue with a maximum of 2 jobs, 1 clone,
  2 inspections and 2 processing workers. Jobs write `samples.jsonl`
  atomically and expose live counters.

## 2. Result

| Measure | Value |
| --- | ---: |
| Candidates discovered/screened | 85 (30 owner-named + 55 discovered) |
| License-approved candidates | 81 |
| Selected repositories | 60 (54 new + 6 reused) |
| Selected repositories completed | **60 / 60** |
| Completed remote repositories in Studio | 61 (includes one excluded fixture repo) |
| Accepted files (selected 60) | 179,477 |
| Rejected files (selected 60) | 116,092 |
| Extracted samples (selected 60) | **2,331,339** |
| Token estimate at ingestion (selected 60) | **259,086,955** |

The two repository names `cli` are `cli/cli` (MIT) and `httpie/cli`
(BSD-3-Clause); they are distinct sources and are both included.

## 3. Integrity verification

For every completed remote repository the following was checked on 2026-11-05:

1. `samples.jsonl` exists and its line count equals the database `samples`
   counter.
2. `repo/.git` exists and `git rev-parse HEAD` equals the pinned commit SHA
   recorded in the database.

Result: **61 of 61 completed remote repositories passed; 0 mismatches, 0 missing
sample files.** The 60 selected repositories account for all 2,331,339 sample
lines used by the expanded corpus.

## 4. Batch history and failures

| Batch | Repositories | Outcome |
| --- | --- | --- |
| 1 | django, pydantic, sqlalchemy, pytest, httpx, requests, black, poetry, uv | 9/9 completed. Ruff initially failed on Windows long paths; fixed with `core.longpaths=true`, then completed. |
| 2 | rich, react, vite, express, prisma, next.js, TypeScript, node, axios, tailwindcss | Recovered after host shutdown. next.js, node, axios and tailwindcss completed; TypeScript stalled and was retried from its verified clone, completing with 236,227 samples. |
| 3 | vuejs/core, microsoft/vscode, ohmyzsh, cli/cli, containers/podman, rust-lang/rustlings, tokio-rs/tokio, BurntSushi/ripgrep, gin-gonic/gin, spf13/cobra | 10/10 completed. ripgrep needed a manual license review (see §5). |
| 4 (final 24) | fzf, nlohmann/json, fmtlib/fmt, googletest, TheAlgorithms/Go, TheAlgorithms/Rust, starlette, graphql-js, microservices-demo, lark, tree-sitter, knex, alembic, pre-commit, httpie/cli, mkdocs, svelte, zod, pnpm, esbuild, click, bandit, jest, vitest | 24/24 completed. |
| Reused | itsdangerous, flask, TheAlgorithms/Python, full-stack-fastapi-template, fastapi, rea | All reprocessed at 500-character chunks and verified. |

Failure handling:

- **TypeScript** and **rea** exceeded the 1,800-second stall timeout while the
  host was suspended. Both were retried explicitly. Retries reused the verified
  clones and completed with 236,227 and 143,045 samples respectively.
- **ripgrep** entered `licence_review` because the import-time detector did not
  recognize its `COPYING` file. Manual review confirmed the file states
  dual-licensing under the Unlicense and MIT, with a full MIT text in
  `LICENSE-MIT`; both are on the allowlist. The approval note and file SHA-256
  are recorded in the repository.
- **cpython** completed extraction (26,012 samples) but remains
  `licence_review`: the PSF license plus historical CWI/CNRI/BeOpen notices are
  not on the permissive allowlist. It is excluded from the corpus.
- **octocat/Hello-World** was rejected with “No usable samples were produced”.
- **build-your-own-x** is retained in Studio but marked `excluded` and is not
  part of the corpus.

## 5. License outcome used by the corpus

- Corpus eligibility: `status=completed`, `license_status=approved`,
  `excluded=0`, `samples>0`, `source_kind=remote`.
- 60 repositories satisfy this: 43 MIT, 8 BSD-3-Clause, 7 Apache-2.0,
  1 BSD-2-Clause, and ripgrep (manually approved MIT/Unlicense dual license).
- No GPL/AGPL/SSPL/proprietary or unknown-license repository is included.
- Every source in the dataset manifest has `status=approved`.

## 6. Storage and limits

- Dataset artifacts occupy 2,267 MiB; clones and samples are additional.
- Free disk at completion: approximately 40 GiB, above the configured 5 GiB
  reserve. No storage limit was hit.
- The 16 GiB processing workspace cap and 200,000-file per-repository cap were
  respected. No repository exceeded the per-repository sample cap.

## 7. Selected repository register

| Name | License | Commit | Accepted files | Samples |
| --- | --- | --- | ---: | ---: |
| alembic | MIT | `1bcba93ea0` | 131 | 4,227 |
| axios | MIT | `1fcaf82dd3` | 469 | 5,994 |
| bandit | Apache-2.0 | `48ef27bd1b` | 271 | 1,795 |
| black | MIT | `b4f1fcae48` | 471 | 13,805 |
| cli (cli/cli) | MIT | `eeb44bc432` | 1,259 | 22,366 |
| cli (httpie/cli) | BSD-3-Clause | `5b604c37c6` | 219 | 1,689 |
| click | BSD-3-Clause | `2247b35ea1` | 163 | 2,875 |
| cobra | Apache-2.0 | `adbc881390` | 59 | 1,355 |
| core (vuejs/core) | MIT | `8b479a8944` | 653 | 12,993 |
| django | BSD-3-Clause | `82dcd46938` | 3,393 | 56,858 |
| esbuild | MIT | `f6058f8364` | 309 | 19,014 |
| express | MIT | `43fca52d28` | 161 | 1,572 |
| fastapi | MIT | `69c67a1672` | 2,692 | 33,713 |
| flask | BSD-3-Clause | `49943b5a94` | 200 | 2,514 |
| fmt | MIT | `4ed3535092` | 129 | 6,563 |
| full-stack-fastapi-template | MIT | `aabb901269` | 186 | 1,297 |
| fzf | MIT | `99bfd5aa0f` | 147 | 3,646 |
| gin | MIT | `0f09c3a9b4` | 124 | 1,885 |
| Go (TheAlgorithms) | MIT | `5ba447ec5f` | 508 | 1,933 |
| googletest | BSD-3-Clause | `a8380b01a2` | 232 | 8,584 |
| graphql-js | MIT | `a58e1fb9c3` | 597 | 13,104 |
| httpx | BSD-3-Clause | `b5addb64f0` | 103 | 1,633 |
| itsdangerous | BSD-3-Clause | `672971d66a` | 43 | 229 |
| jest | MIT | `72614448ec` | 2,740 | 19,596 |
| json | MIT | `e48800f09d` | 1,341 | 27,988 |
| knex | MIT | `e25d54bcb7` | 488 | 8,151 |
| lark | MIT | `9a4fb9c745` | 147 | 1,813 |
| microservices-demo | Apache-2.0 | `c7cb6d5bfd` | 257 | 1,593 |
| mkdocs | BSD-2-Clause | `2862536793` | 156 | 3,272 |
| next.js | MIT | `d51a84ecf7` | 24,237 | 175,283 |
| node | MIT | `8337f973de` | 13,595 | 150,827 |
| ohmyzsh | MIT | `b509b1c6ed` | 967 | 9,068 |
| pnpm | MIT | `5038f0a307` | 8,848 | 131,630 |
| podman | Apache-2.0 | `8d37a39bb1` | 2,616 | 31,117 |
| poetry | MIT | `6ecadf5b71` | 685 | 8,250 |
| pre-commit | MIT | `ec9aad4a33` | 174 | 1,564 |
| prisma | Apache-2.0 | `bb69b5cc06` | 9,167 | 125,945 |
| pydantic | MIT | `a1752092ad` | 3,275 | 26,051 |
| pytest | MIT | `08017d9ada` | 575 | 11,944 |
| Python (TheAlgorithms) | MIT | `574d100b71` | 1,466 | 20,645 |
| rea | MIT | `d896ab7bd7` | 7,005 | 143,045 |
| react | MIT | `76baa3b543` | 6,577 | 64,416 |
| requests | Apache-2.0 | `3c7baaa05a` | 106 | 1,389 |
| rich | MIT | `9d8f9a372c` | 310 | 4,511 |
| ripgrep | Manual: MIT/Unlicense | `91f5d22ef4` | 175 | 5,220 |
| ruff | MIT | `0a159ee1a3` | 6,568 | 148,796 |
| Rust (TheAlgorithms) | MIT | `fed66cb0c7` | 442 | 4,399 |
| rustlings | MIT | `f7b9b3c588` | 281 | 1,182 |
| sqlalchemy | MIT | `9a77da0271` | 663 | 43,684 |
| starlette | BSD-3-Clause | `0f08970e5c` | 131 | 2,328 |
| svelte | MIT | `7775f73b7c` | 7,898 | 17,953 |
| tailwindcss | MIT | `6430ecba97` | 496 | 11,120 |
| tokio | MIT | `695a07dd5e` | 878 | 13,874 |
| tree-sitter | MIT | `62816e1c0d` | 572 | 8,395 |
| TypeScript | Apache-2.0 | `e1a9b0b849` | 39,687 | 236,227 |
| uv | MIT | `4470c33bd7` | 1,547 | 88,669 |
| vite | MIT | `1f60d62b83` | 1,989 | 11,799 |
| vitest | MIT | `71ad4dfa1d` | 2,786 | 20,496 |
| vscode | MIT | `aa078fca7d` | 17,503 | 520,408 |
| zod | MIT | `93b7a62a64` | 610 | 9,047 |

## 8. Safety confirmations

- No verified clone was replaced, deleted or reset.
- No original repository was modified.
- No repository setup script or package install was executed.
- No repository was license-approved without recorded evidence; the one manual
  review (ripgrep) records the exact file, SHA-256 and reasoning.
- No training was started from the acquired data.
