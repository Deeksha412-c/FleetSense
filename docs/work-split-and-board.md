# FleetSense Phase 2 — Work Split & GitHub Projects Board Plan

**PRD reference:** Section 8 (*Team structure and ways of working*) & Section 12 (*Support and escalation*)
**Last updated:** `28 Dec 2026`

> **Team status note:** As of `28 Dec 2026`, teammates have not yet joined active work on this repository. Per **PRD Section 8**:
> - *In teams of three*, the Platform engineer's work is shared.
> - *An intern working alone* delivers the Phase with a reduced dashboard.
>
> All completed work below is honestly attributed to `Deeksha412-c`. Replace `<Teammate TBD>` once teammates onboard and confirm ownership, and flag inactivity in the **LogicVeda weekly check-in** (PRD Section 12 Escalation path #3) so the mentor is notified early.

---

## Card 1 — Role Matrix (PRD Section 8)

| Role | Part owned (end to end) | Shared responsibility | Current owner |
|---|---|---|---|
| **Data engineer** | Ingestion, warehouse models, data-quality checks | Reproducibility: one command rebuilds everything from raw data | `Deeksha412-c` *(acting; `<Teammate TBD>`)* |
| **Analyst** | Metric definitions, exploratory analysis, operations dashboard | Documentation: data dictionary, decision log, findings report | `Deeksha412-c` *(acting; `<Teammate TBD>`)* |
| **Machine-learning engineer** | Features, models, evaluation and backtesting | Experiment tracking and the model card | `Deeksha412-c` *(acting; `<Teammate TBD>`)* |
| **Platform engineer** | Pipelines, CI, API serving, monitoring | Delivery: Docker, hosting, scheduled runs, run logs | `Deeksha412-c` *(acting; shared if team of 3)* |

---

## GitHub Projects Board Columns: `To do` · `Doing` · `Done`

Every story below includes **Role**, **Acceptance Criteria**, and **Test / Verification** (copy-paste each row as a Draft Issue card on `https://github.com/Deeksha412-c/FleetSense/projects`).

### Column: `Done`

| # | Story | Role (Owner) | Acceptance Criteria | Test / Verification |
|---|---|---|---|---|
| 1 | Repo setup, `uv.lock`, `Makefile`, CI (`pytest`, `ruff`, `gitleaks`) | Platform (`Deeksha412-c`) | `make` / `make help` lists commands; `uv.lock` matches fresh install; CI green on `main` | GitHub Actions Run `#3` (`288d1a0`); `uv lock --check` |
| 2 | One-page Phase 2 summary (`docs/phase2-summary.md`) | Analyst (`Deeksha412-c`) | States 7-day hourly goal in own words, data window (`2025-01..2025-12`), and client district question | File check: `docs/phase2-summary.md` |
| 3 | Pre-feature validation gate & quarantine (`validation.py`) | Data (`Deeksha412-c`) | Stops pipeline on failure; writes failing rows with `reason` to `trips_quarantine`; logs counts in `validation_run_log` | `tests/test_validation.py` (`4 passed`); `validation_run_log` (`48,722,602 = 45,327,684 + 3,394,918`) |
| 4 | Feature pipeline over DuckDB/Parquet + holiday flags (`features.py`) | ML (`Deeksha412-c`) | `make features` builds lag, rolling, calendar, DST, and US federal holiday features | `tests/test_features_{spine,calendar,holidays,lags,rolling}.py` (`12 passed`) |
| 5 | Temporal leakage check & feature time-window ADR | ML (`Deeksha412-c`) | Leakage test fails if a feature uses future hours; all 35 columns documented in ADR `0002` | `tests/test_features_leakage.py` (`5 passed`, incl. 3 negative controls) |
| 6 | Seasonal-naive baseline scored on 4 folds + MLflow run | ML (`Deeksha412-c`) | Fold score table exists; 1 MLflow run logs params, data version, seed, metrics; UI opens | `tests/test_baseline.py` (`4 passed`); MLflow run `7bf59872b63e4303a975a46dd9943686` |
| 7 | LightGBM (`L1`, `Poisson`) vs `statsmodels` (`STL+ARIMA`) comparison | ML (`Deeksha412-c`) | Both families forecast 4 folds beside seasonal-naive in comparison CSVs & MLflow | `tests/test_train.py` (`3 passed`); `reports/tables/model_comparison_folds.csv` |
| 8 | MLflow audit & champion selection ADR `0003` | ML (`Deeksha412-c`) | Every run shows params, data version, seed, metrics, artefact; chosen run ID logged | `docs/decisions/0003-model-selection.md` (`lgbm_l1`, `cf4273279cd14b5090ad681e7ca55516`) |
| 9 | Segmented evaluation report naming losing segments | Analyst / ML (`Deeksha412-c`) | Error reported overall, by `zone_tier`, `hour_band`, fold, district, and hour; losing slices named | `tests/test_evaluate.py` (`1 passed`); `reports/evaluation.md` |
| 10 | Client requirement (FR-2.08): district mapping, rollups & dual-view API | Data / Platform (`Deeksha412-c`) | 265 zones → 11 districts; `district_trips` target & eval documented; API returns both views | `tests/test_districts.py` (`4 passed`), `tests/test_api.py` (`2 passed`); `make districts` |
| 11 | CR-2 impact estimate (dated `28 Dec 2026`) | Analyst (`Deeksha412-c`) | Covers what changes, effort (`13–16 h`), risks, and re-plan after `21 Dec` | `docs/cr-2-impact-estimate.md` |
| 12 | CR-2 4-hour shifts, conformal 80% intervals & coverage | ML / Platform (`Deeksha412-c`) | `/shifts` endpoints in OpenAPI return `[lower, upper]`; OOS coverage computed (`76.44%` zone / `61.47%` district) | `tests/test_shifts.py` (`4 passed`), `tests/test_api.py`; MLflow `efa82927c73f461cb623196911ddfe60` |
| 13 | Deployed FastAPI service on Render + `/version` + `/docs` + timing | Platform (`Deeksha412-c`) | Live URL returns 7-day forecasts for 3 zones, `/version`, `/docs`; local `p95 = 13.2 ms` logged | `https://fleetsense-api-d2pu.onrender.com/docs`; `docs/release-notes.md` |
| 14 | Model card, runbook, DQ report, test report, user guide, changelog | Analyst / ML (`Deeksha412-c`) | All required Phase 2 docs exist with verified metrics, known weaknesses, and rollback steps | `docs/{model-card,runbook,data-quality-report,test-report,user-guide}.md`, `CHANGELOG.md` |

### Column: `Doing`

| # | Story | Role (Owner) | Acceptance Criteria | Test / Verification |
|---|---|---|---|---|
| 15 | Confirm team role split & flag inactive teammates | Shared (`Deeksha412-c` + Mentor) | Each active teammate named on 1 role + 1 shared responsibility (or solo/3-person scope confirmed by mentor) | GitHub Projects board + LogicVeda weekly check-in |

### Column: `To do`

| # | Story | Role (Owner) | Acceptance Criteria | Test / Verification |
|---|---|---|---|---|
| 16 | Mentor approval of `docs/technical-design.md` (M2.1) | Shared (`<Mentor>`) | Written approval recorded in Section 10 or PR comment | PR review link in `docs/technical-design.md` Section 10 |
| 17 | Merge docs PR & tag `v2.0.0` on `main` with green CI (D-2.1) | Platform (`Deeksha412-c`) | Tag `v2.0.0` exists on `main`; GitHub Actions run on tag `v2.0.0` is green (`pytest`, `ruff`, `gitleaks`) | GitHub Actions tag run + `git tag -l v2.0.0` |
| 18 | Deploy Streamlit dashboard & add live URL (D-2.2) | Analyst (`<Teammate TBD / Deeksha412-c>`) | Live Streamlit link added to `docs/user-guide.md` and `docs/release-notes.md` (reduced scope if solo) | Open URL and confirm renders without error |
| 19 | Individual contribution statements (D-2.9) | All active interns | Each intern records part owned and links to their pull requests | `docs/contributions.md` / LogicVeda form |
| 20 | Record demo video, feedback video & submit on LogicVeda | All active interns | Submission includes live link, demo video, feedback video, report, model card, runbook, repo & `v2.0.0` tag | LogicVeda submission confirmation before `7 Jan 2027, 11:59 pm IST` |
