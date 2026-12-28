# Release Checklist — `v2.0.0` (Deliverables D-2.1 to D-2.9)

**Release deadline:** `7 Jan 2027, 11:59 pm IST` (submission window opens `2 Jan 2027`)
**Checklist last updated:** `28 Dec 2026`

## Repository Deliverables (PRD Section 9)

- [ ] **D-2.1 — Git tag `v2.0.0` on `main` with passing CI; mentor access**
  - [x] CI workflow updated to trigger on `v*` tags ([.github/workflows/ci.yml](../.github/workflows/ci.yml))
  - [ ] Merge this docs PR to `main`, create & push tag `v2.0.0` (`git tag -a v2.0.0 -m "Release v2.0.0" && git push origin v2.0.0`), confirm CI run on tag `v2.0.0` is green
  - [ ] Confirm mentor has repository access on GitHub
- [ ] **D-2.2 — Deployed dashboard & prediction API + short first-time user guide**
  - [x] Prediction API deployed & verified: https://fleetsense-api-d2pu.onrender.com (`/docs`, `/version`, 3 zones verified)
  - [x] First-time user guide: [docs/user-guide.md](user-guide.md)
  - [ ] Add live Streamlit Community Cloud dashboard URL to `docs/user-guide.md` and `docs/release-notes.md`
- [ ] **D-2.3 — Technical design document and decision log**
  - [x] Design doc complete: [docs/technical-design.md](technical-design.md) (incl. targets, zero-leakage features, split plan, baseline, CR-2, FR-2.08 client target, API contract)
  - [x] Decision records `0001`–`0004` in [docs/decisions/](decisions/)
  - [ ] Record written **mentor approval** in `docs/technical-design.md` Section 10
- [x] **D-2.4 — Data-quality report**
  - [x] [docs/data-quality-report.md](data-quality-report.md) + [reports/tables/validation_quarantine_summary.csv](../reports/tables/validation_quarantine_summary.csv) (`48,722,602 = 45,327,684 + 3,394,918`)
- [x] **D-2.5 — Test report**
  - [x] [docs/test-report.md](test-report.md) (full pytest suite summary + CI reference; update with final `v2.0.0` tag CI run link once tagged)
- [x] **D-2.6 — Model card and evaluation report**
  - [x] [docs/model-card.md](model-card.md) (intended use, training data, metrics by segment, CR-2 intervals, FR-2.08 districts, known weaknesses, when not to trust)
  - [x] [reports/evaluation.md](../reports/evaluation.md) (with all losing segments explicitly named)
- [x] **D-2.7 — Release notes (incl. CR-2 estimate & outcome) + `CHANGELOG.md`**
  - [x] [docs/release-notes.md](release-notes.md) (with live API URL & timing run)
  - [x] [docs/cr-2-impact-estimate.md](cr-2-impact-estimate.md)
  - [x] [CHANGELOG.md](../CHANGELOG.md)
- [x] **D-2.8 — Runbook**
  - [x] [docs/runbook.md](runbook.md) (rebuild from raw data, add a new month, verify logs, roll back, redeploy Render bundle, troubleshooting)
- [ ] **D-2.9 — Individual contribution statement**
  - [ ] Fill in part owned + PR links for each team member (track on GitHub Projects board)

## LogicVeda Submission Items (Manual — Outside Repository)

- [ ] **GitHub Projects board:** Track the unchecked items above (tag `v2.0.0`, mentor approval, dashboard URL, individual contribution links, videos, LogicVeda upload)
- [ ] **Demo video:** Record walkthrough of deployed API (`/docs`, 3 zones, shifts, district rollup), dashboard, MLflow UI, and backtest findings
- [ ] **Feedback video:** Record team reflection / internship feedback video
- [ ] **Report upload:** Upload evaluation/findings report alongside [docs/model-card.md](model-card.md) and [docs/runbook.md](runbook.md)
- [ ] **Final LogicVeda submission:** Submit live link, demo video, feedback video, report, model card, runbook, source repo link, and `v2.0.0` tag before `7 Jan 2027, 11:59 pm IST`
