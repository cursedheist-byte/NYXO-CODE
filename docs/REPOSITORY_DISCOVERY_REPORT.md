# Repository Discovery Report

**Date:** 2026-11-05  
**Candidate register:** `configs/data/repository_candidates.json`  
**Screening evidence:** `studio/workspace/license_screen/`

## Objective and method

The acquisition round started from the 30 repositories named by the owner and added independently discovered repositories across Python, JavaScript/TypeScript, Rust, Go, C/C++, algorithms, backend/frontend/full-stack, databases, APIs, testing/debugging, developer tooling, compilers/interpreters, package managers/build systems, architecture, documentation tooling, and security.

Discovery steps:

1. Build a candidate register with category and rationale for each repository.

2. Resolve the default-branch HEAD SHA with `git ls-remote --symref` (no clone).

3. Fetch the real license files at that SHA, hash them, and classify them against the permissive allowlist.

4. Keep every file as evidence; do not approve missing, unknown, copyleft, or mixed licenses.

5. Select a balanced set that fits disk, time, Windows path limits, and avoids near-duplicate frameworks.


## Screening totals

- Unique candidates: **85** (30 owner-named + 55 discovered)
- Approved: **81**
- Pending owner review: **2** (CPython, mypy)
- Excluded: **2** (Git, TheAlgorithms/JavaScript — GPL)
- Recommended target met: **60 repositories** selected (54 new + 6 reused). The approval pool (81) exceeds the 50–60 target; the selection deliberately stays within it rather than importing every approved source.

## Owner-named repositories (30)

| Repository | Category | SPDX | Screen | Selection |
|---|---|---|---|---|
| Textualize/rich | python_backend | MIT | approved | selected |
| astral-sh/ruff | python_backend | MIT | approved | selected |
| astral-sh/uv | python_backend | MIT | approved | selected |
| axios/axios | javascript_typescript | MIT | approved | selected |
| cli/cli | developer_tools | MIT | approved | selected |
| containers/podman | developer_tools | Apache-2.0 | approved | selected |
| django/django | python_backend | BSD-3-Clause | approved | selected |
| encode/httpx | python_backend | BSD-3-Clause | approved | selected |
| expressjs/express | javascript_typescript | MIT | approved | selected |
| facebook/react | javascript_typescript | MIT | approved | selected |
| git/git | developer_tools | GPL-2.0 | excluded | eligible |
| microsoft/TypeScript | javascript_typescript | Apache-2.0 | approved | selected |
| microsoft/vscode | developer_tools | MIT | approved | selected |
| nodejs/node | javascript_typescript | MIT | approved | selected |
| ohmyzsh/ohmyzsh | developer_tools | MIT | approved | selected |
| pallets/flask | python_backend | BSD-3-Clause | approved | reused |
| prisma/prisma | javascript_typescript | Apache-2.0 | approved | selected |
| psf/black | python_backend | MIT | approved | selected |
| psf/requests | python_backend | Apache-2.0 | approved | selected |
| pydantic/pydantic | python_backend | MIT | approved | selected |
| pytest-dev/pytest | python_backend | MIT | approved | selected |
| python-poetry/poetry | python_backend | MIT | approved | selected |
| python/cpython | python_backend | none | pending | eligible |
| python/mypy | python_backend | none | pending | eligible |
| sqlalchemy/sqlalchemy | python_backend | MIT | approved | selected |
| tailwindlabs/tailwindcss | javascript_typescript | MIT | approved | selected |
| tiangolo/fastapi | python_backend | MIT | approved | reused |
| vercel/next.js | javascript_typescript | MIT | approved | selected |
| vitejs/vite | javascript_typescript | MIT | approved | selected |
| vuejs/core | javascript_typescript | MIT | approved | selected |

## Independently discovered repositories (55)

| Repository | Category | SPDX | Screen | Selection |
|---|---|---|---|---|
| TheAlgorithms/Go | algorithms | MIT | approved | selected |
| TheAlgorithms/JavaScript | algorithms | GPL-3.0 | excluded | eligible |
| TheAlgorithms/Rust | algorithms | MIT | approved | selected |
| trekhleb/javascript-algorithms | algorithms | MIT | approved | eligible |
| encode/starlette | api | BSD-3-Clause | approved | selected |
| graphql/graphql-js | api | MIT | approved | selected |
| hapijs/hapi | api | BSD-2-Clause | approved | eligible |
| honojs/hono | api | MIT | approved | eligible |
| GoogleCloudPlatform/microservices-demo | architecture_fullstack | Apache-2.0 | approved | selected |
| gothinkster/realworld | architecture_fullstack | MIT | approved | eligible |
| medusajs/medusa | architecture_fullstack | MIT | approved | eligible |
| fmtlib/fmt | c_cpp | MIT | approved | selected |
| google/googletest | c_cpp | BSD-3-Clause | approved | selected |
| jqlang/jq | c_cpp | MIT | approved | eligible |
| nlohmann/json | c_cpp | MIT | approved | selected |
| antlr/antlr4 | compilers_interpreters | BSD-2-Clause | approved | eligible |
| lark-parser/lark | compilers_interpreters | MIT | approved | selected |
| tree-sitter/tree-sitter | compilers_interpreters | MIT | approved | selected |
| knex/knex | databases | MIT | approved | selected |
| sqlalchemy/alembic | databases | MIT | approved | selected |
| typeorm/typeorm | databases | MIT | approved | eligible |
| httpie/cli | developer_tools | BSD-3-Clause | approved | selected |
| pre-commit/pre-commit | developer_tools | MIT | approved | selected |
| docsifyjs/docsify | documentation_tooling | MIT | approved | eligible |
| mkdocs/mkdocs | documentation_tooling | BSD-2-Clause | approved | selected |
| colinhacks/zod | frontend | MIT | approved | selected |
| preactjs/preact | frontend | MIT | approved | eligible |
| sveltejs/svelte | frontend | MIT | approved | selected |
| caddyserver/caddy | go | Apache-2.0 | approved | eligible |
| gin-gonic/gin | go | MIT | approved | selected |
| go-kit/kit | go | MIT | approved | eligible |
| gofiber/fiber | go | MIT | approved | eligible |
| junegunn/fzf | go | MIT | approved | selected |
| spf13/cobra | go | Apache-2.0 | approved | selected |
| evanw/esbuild | package_managers_build | MIT | approved | selected |
| pnpm/pnpm | package_managers_build | MIT | approved | selected |
| pypa/pipx | package_managers_build | MIT | approved | eligible |
| rollup/rollup | package_managers_build | MIT | approved | eligible |
| celery/celery | python_backend | BSD-3-Clause | approved | eligible |
| pallets/click | python_backend | BSD-3-Clause | approved | selected |
| pallets/jinja | python_backend | BSD-3-Clause | approved | eligible |
| BurntSushi/ripgrep | rust | MIT | approved | selected |
| clap-rs/clap | rust | MIT | approved | eligible |
| rust-lang/book | rust | MIT | approved | eligible |
| rust-lang/rustlings | rust | MIT | approved | selected |
| serde-rs/serde | rust | MIT | approved | eligible |
| tokio-rs/tokio | rust | MIT | approved | selected |
| PyCQA/bandit | security | Apache-2.0 | approved | selected |
| bridgecrewio/checkov | security | Apache-2.0 | approved | eligible |
| gitleaks/gitleaks | security | MIT | approved | eligible |
| getsentry/sentry-python | testing_debugging | MIT | approved | eligible |
| jestjs/jest | testing_debugging | MIT | approved | selected |
| testing-library/react-testing-library | testing_debugging | MIT | approved | eligible |
| tox-dev/tox | testing_debugging | MIT | approved | eligible |
| vitest-dev/vitest | testing_debugging | MIT | approved | selected |

## Selected acquisition set

| Repository | Category | Origin | SPDX |
|---|---|---|---|
| django/django | python_backend | owner_named | BSD-3-Clause |
| pydantic/pydantic | python_backend | owner_named | MIT |
| sqlalchemy/sqlalchemy | python_backend | owner_named | MIT |
| pytest-dev/pytest | python_backend | owner_named | MIT |
| encode/httpx | python_backend | owner_named | BSD-3-Clause |
| psf/requests | python_backend | owner_named | Apache-2.0 |
| astral-sh/ruff | python_backend | owner_named | MIT |
| psf/black | python_backend | owner_named | MIT |
| python-poetry/poetry | python_backend | owner_named | MIT |
| astral-sh/uv | python_backend | owner_named | MIT |
| Textualize/rich | python_backend | owner_named | MIT |
| facebook/react | javascript_typescript | owner_named | MIT |
| vitejs/vite | javascript_typescript | owner_named | MIT |
| vercel/next.js | javascript_typescript | owner_named | MIT |
| expressjs/express | javascript_typescript | owner_named | MIT |
| prisma/prisma | javascript_typescript | owner_named | Apache-2.0 |
| microsoft/TypeScript | javascript_typescript | owner_named | Apache-2.0 |
| nodejs/node | javascript_typescript | owner_named | MIT |
| axios/axios | javascript_typescript | owner_named | MIT |
| tailwindlabs/tailwindcss | javascript_typescript | owner_named | MIT |
| vuejs/core | javascript_typescript | owner_named | MIT |
| microsoft/vscode | developer_tools | owner_named | MIT |
| ohmyzsh/ohmyzsh | developer_tools | owner_named | MIT |
| cli/cli | developer_tools | owner_named | MIT |
| containers/podman | developer_tools | owner_named | Apache-2.0 |
| rust-lang/rustlings | rust | discovered | MIT |
| tokio-rs/tokio | rust | discovered | MIT |
| BurntSushi/ripgrep | rust | discovered | MIT |
| gin-gonic/gin | go | discovered | MIT |
| spf13/cobra | go | discovered | Apache-2.0 |
| junegunn/fzf | go | discovered | MIT |
| nlohmann/json | c_cpp | discovered | MIT |
| fmtlib/fmt | c_cpp | discovered | MIT |
| google/googletest | c_cpp | discovered | BSD-3-Clause |
| TheAlgorithms/Go | algorithms | discovered | MIT |
| TheAlgorithms/Rust | algorithms | discovered | MIT |
| encode/starlette | api | discovered | BSD-3-Clause |
| graphql/graphql-js | api | discovered | MIT |
| GoogleCloudPlatform/microservices-demo | architecture_fullstack | discovered | Apache-2.0 |
| lark-parser/lark | compilers_interpreters | discovered | MIT |
| tree-sitter/tree-sitter | compilers_interpreters | discovered | MIT |
| knex/knex | databases | discovered | MIT |
| sqlalchemy/alembic | databases | discovered | MIT |
| pre-commit/pre-commit | developer_tools | discovered | MIT |
| httpie/cli | developer_tools | discovered | BSD-3-Clause |
| mkdocs/mkdocs | documentation_tooling | discovered | BSD-2-Clause |
| sveltejs/svelte | frontend | discovered | MIT |
| colinhacks/zod | frontend | discovered | MIT |
| pnpm/pnpm | package_managers_build | discovered | MIT |
| evanw/esbuild | package_managers_build | discovered | MIT |
| pallets/click | python_backend | discovered | BSD-3-Clause |
| PyCQA/bandit | security | discovered | Apache-2.0 |
| jestjs/jest | testing_debugging | discovered | MIT |
| vitest-dev/vitest | testing_debugging | discovered | MIT |

Reused repositories from earlier sessions: `tiangolo/fastapi`, `pallets/flask`, `TheAlgorithms/Python`, `pallets/itsdangerous`, `fastapi/full-stack-fastapi-template`, `morluto/rea`.

## Selection rationale

- Language balance: Python backends, JavaScript/TypeScript frontends and tooling, Rust systems code, Go services/CLIs, C/C++ libraries, and algorithm collections.

- Engineering depth: frameworks, ORMs, package managers, build tools, compilers, parsers, test frameworks, security scanners, documentation tooling, and full-stack reference applications.

- Licensing: every selected repository passed the permissive allowlist screen; no GPL/AGPL/SSPL, no missing license, no mixed license was included.

- Redundancy control: overlapping web frameworks and ORMs were trimmed (for example hapi, hono, typeorm, rollup, sentry-python, checkov, medusa were eligible but not selected) so the corpus covers distinct engineering patterns.

- Scale control: 60 repositories with shallow clone, 5,120 KB file cap, 200,000 file cap, and a 16 GB processing workspace cap.


## Failures and resolutions

- **ruff:** first clone failed on Windows long paths (`Filename too long`). Fixed by running Git with `-c core.longpaths=true`; retry completed with 148,796 samples.

- **next.js, TypeScript:** processing was interrupted by a host shutdown. Both clones were verified at their pinned SHAs; the Studio requeued the imports and reused the verified clones instead of re-downloading.

- **Git:** GPL-2.0, excluded despite being owner-named.

- **CPython:** PSF license, not on the allowlist; pending owner review and excluded from corpus builds.

- **mypy:** MIT text mixed with PSF statements; pending owner review.

- **build-your-own-x:** manual earlier approval had no license evidence; excluded from corpus eligibility.

