# Who Is Banked in East Africa? Financial Inclusion Analysis & Prediction

![CI](https://github.com/Calvin-Gacheru/financial-inclusion-east-africa/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Data](https://img.shields.io/badge/data-FinScope%2023%2C524%20adults-orange)

An end-to-end data science project on **real household survey data from Kenya, Rwanda, Tanzania and Uganda**. It measures how unequal bank-account ownership is, separates real gaps from differences in education and work, builds a calibrated model of who is banked, and serves it through a REST API.

> **Full analysis with outputs and interpretation:** [`notebooks/financial_inclusion_analysis.ipynb`](notebooks/financial_inclusion_analysis.ipynb)

---

## Table of contents
1. [Problem](#1-problem)
2. [Key findings](#2-key-findings)
3. [Data science lifecycle](#3-data-science-lifecycle)
4. [Data](#4-data)
5. [Methodology](#5-methodology)
6. [Results and interpretation](#6-results-and-interpretation)
7. [Deployment: REST API](#7-deployment-rest-api)
8. [MLOps](#8-mlops)
9. [Reproducing the project](#9-reproducing-the-project)
10. [Project structure](#10-project-structure)
11. [Testing and CI](#11-testing-and-ci)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [References](#13-references)

---

## 1. Problem
Only about **one in seven adults** in the four countries surveyed has a bank account. Banks, SACCOs, fintechs and policymakers need answers to three questions:

1. **Who is excluded?** How large are the gaps by country, gender, location, education and occupation?
2. **Why?** How much of each gap remains once the other factors are held constant?
3. **Where to act?** Can we predict account ownership well enough to size and target outreach, and who are the "near-banked"?

## 2. Key findings
| | Finding |
|---|---|
| 🌍 | **Kenya leads at 25.1%** banked, vs 11.5% (Rwanda), 9.2% (Tanzania) and 8.6% (Uganda). |
| 🎓 | **Education is the strongest factor.** Compared with no schooling, adjusted odds are ~5× with secondary and **~20× with tertiary** education. |
| 💼 | **Formal employees** have ~7–8× the odds of informal workers. Salaries paid into accounts pull people into banking. |
| 📱 | **Phone access**: 18.4% banked with a phone vs **1.7%** without (adjusted +15 pts). |
| ♀️ | **Gender gap**: 8.3 pts raw → **4.0 pts after controls**. Half is explained by education and work; half isn't. |
| 🏞️ | **Rural gap**: 6.2 pts raw → 2.4 pts after controls. It's mostly about *who* lives in rural areas. |
| 🤖 | Model on 10 survey questions: **ROC-AUC 0.867, PR-AUC 0.580**, well calibrated in every country. |
| 🎯 | **22% of Kenya's unbanked adults** have a "banked" profile, vs ~5% elsewhere. They're a natural audience for mobile-linked accounts. |

## 3. Data science lifecycle
Every stage of the lifecycle is implemented, tested and documented:

| # | Stage | What was done | Where |
|---|---|---|---|
| 1 | **Problem framing** | Who is excluded, why, and where to act | README §1 |
| 2 | **Data acquisition** | FinScope survey from verified mirrors (SHA-256) | `data.py` |
| 3 | **Validation & cleaning** | pandera schema incl. country-to-year consistency; merged 'don't know' codes | `validate.py`, `data.py` |
| 4 | **Exploratory analysis** | Banked rates by group with Wilson 95% CIs | `insights.py`, notebook §2 |
| 5 | **Statistical inference** | Logistic regression with fixed effects, robust SEs, marginal effects | `insights.py`, notebook §3 |
| 6 | **Modelling** | Baseline, logistic regression, random forest, LightGBM; 5-fold CV | `train.py` |
| 7 | **Evaluation** | ROC/PR-AUC, per-country AUC, calibration, out-of-fold threshold | `train.py`, notebook §5 |
| 8 | **Interpretation** | Permutation importance, error profile, near-banked segment | notebook §5–6 |
| 9 | **Deployment** | FastAPI propensity service, Docker image published to GHCR | `api.py`, `release.yml` |
| 10 | **Monitoring** | Prediction logs, PSI drift report, Prometheus metrics, fairness gate | `monitoring.py` |

## 4. Data
| | |
|---|---|
| **Source** | FinScope surveys by the Financial Sector Deepening (FSD) network, published by [Zindi](https://zindi.africa/competitions/financial-inclusion-in-africa) |
| **Rows** | 23,524 adults (Kenya 2018: 6,068 · Rwanda 2016: 8,735 · Tanzania 2017: 6,620 · Uganda 2018: 2,101) |
| **Target** | `bank_account` (Yes/No): 14.1% Yes |
| **Features** | country, year, location type, cellphone access, household size, age, gender, relationship with head of household, marital status, education level, job type |
| **Quality** | No missing values. Each country has a single survey year. |

**Integrity check:** Zindi requires a login to download, so `data.py` fetches the file from public GitHub mirrors and **verifies its SHA-256 fingerprint** (`05c0e080…41ed34`). Four independent mirrors were found to be byte-for-byte identical. If no mirror matches, the pipeline stops instead of using unverified data. You can also download `Train.csv` from Zindi yourself and save it as `data/raw/financial_inclusion.csv`.

## 5. Methodology
```
data.py      download from mirrors → SHA-256 check → clean (merge "don't know" codes, binary target)
   │
insights.py  ① raw rates with Wilson 95% CIs by group
   │         ② logistic regression with country fixed effects, robust (HC1) SEs → adjusted odds ratios
   │         ③ raw vs adjusted gaps via average marginal effects
   │         ④ near-banked segment (unbanked people with a high predicted probability)
   │
train.py     80/20 split stratified by country × target
   │         5-fold CV: prior baseline, logistic regression, random forest, LightGBM (select on PR-AUC)
   │         F1-optimal threshold from out-of-fold predictions (test set untouched)
   │         test evaluation: ROC/PR-AUC, per-country AUC, calibration, permutation importance
   │
api.py       FastAPI propensity service → Docker
```
**Design choices**
- **PR-AUC over accuracy.** Predicting "nobody is banked" scores 86% accuracy and is useless.
- **Explanation and prediction are kept separate.** The interpretable regression answers *why*; the tree ensemble answers *who*. Each is judged on its own terms.
- **Gaps get confidence intervals.** Uganda has only 2,101 respondents, so its intervals are visibly wider.

## 6. Results and interpretation

### 6.1 Raw gaps
![Inclusion gaps](reports/inclusion_gaps.png)

Every dimension shows large gaps. The steepest are **education** (4% → 57%), **job type** (2% with no income → 78% in government jobs) and **phone access** (1.7% → 18.4%). The **gender gap appears in every country**: men are 1.6–2.1× as likely to be banked.

### 6.2 Adjusted effects: which gaps are real?
![Odds ratios](reports/odds_ratios.png)

*Reference person: Rwanda, male, urban, no formal education, informally employed. McFadden pseudo-R² = 0.285.*

| Gap | Raw | Adjusted | Explained by other factors |
|---|---|---|---|
| Men vs women | 8.3 pts | **4.0 pts** | 52% |
| Urban vs rural | 6.2 pts | **2.4 pts** | 61% |

**Reading the chart:** a point to the right of the dashed line raises the odds of being banked. Education and formal employment dominate. After controls, **women still have about 37% lower odds** (OR 0.63, 95% CI 0.58–0.69), a gap that education, work and location can't explain. Plausible drivers are ID and collateral requirements and social norms; the data can't test these. Country effects also persist: Tanzania and Uganda have ~62% lower odds than Rwanda, while Kenya is 44% higher.

### 6.3 Predictive model
| Model | CV ROC-AUC | CV PR-AUC |
|---|---|---|
| Prior baseline | 0.500 | 0.141 |
| Logistic regression | 0.851 | 0.563 |
| LightGBM | 0.863 | 0.585 |
| **Random forest (selected)** | **0.862** | **0.588** |

**Held-out test set (4,705 people):** ROC-AUC **0.867**, PR-AUC **0.580**. At the threshold chosen out-of-fold (0.28): precision 52%, recall 60%, F1 0.557, which is **3.7× better than random** at finding banked people.

![Model evaluation](reports/model_evaluation.png)

- **Calibrated in every country.** Kenya's mean prediction is 25.1% vs an actual 25.1%; Tanzania 9.6% vs 9.1%. The probabilities can be used to size markets.
- **Within-country AUC:** Tanzania 0.92 · Uganda 0.84 · Kenya 0.83 · Rwanda 0.82.
- **Typical errors:** banked people the model misses are mostly rural (70%), have primary education (61%) and are farmers or informal workers. Their financial lives aren't captured by 10 questions.

### 6.4 The near-banked
| Country | Unbanked adults (test) | Share with a "banked" profile |
|---|---|---|
| **Kenya** | 909 | **22.0%** |
| Rwanda | 1,547 | 5.9% |
| Tanzania | 1,203 | 5.3% |
| Uganda | 384 | 4.4% |

All near-banked respondents have phones, 59% are urban, and most have secondary education and are self-employed. In Kenya, demographics aren't what keeps them out, so **product and channel design** (e.g. accounts linked to mobile money) is the lever. In the other countries the unbanked differ structurally, so expanding access matters more than marketing.

## 7. Deployment: REST API
```bash
make serve     # → http://localhost:8000/docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "country": "Kenya", "location_type": "Urban", "age_of_respondent": 29,
  "gender_of_respondent": "Female", "education_level": "Tertiary education",
  "job_type": "Formally employed Private"}'
```
```json
{"probability_banked": 0.8532, "likely_banked": true, "propensity": "high"}
```
A rural Ugandan farmer, female, 45, no formal education and no phone, scores **0.013**. Docker: `make all && make docker`.

> ⚠️ This is a market-sizing and outreach-planning tool. It must **not** be used to grant or refuse individual financial services.

## 8. MLOps
The project runs like a production ML system, not just a notebook.

```
 git push ─► CI: lint ─► unit tests ─► full pipeline on real data ─► quality gates ─┐
                                        (validation → training → evaluation)        │ pass
                                        MLflow logs every run + registers model     ▼
                                                                 Release: build Docker image ─► push ghcr.io/<owner>/financial-inclusion-east-africa
```

| Capability | Implementation | Try it |
|---|---|---|
| **Experiment tracking & model registry** | MLflow logs parameters, metrics, plots and the model on every run, and registers `financial-inclusion-propensity` with a new version each time | `make all && make mlflow-ui` |
| **Reproducible pipeline** | DVC pipeline (`dvc.yaml`) with data, models and metrics as tracked outputs. Only changed stages re-run | `dvc repro` · `dvc metrics diff` |
| **Data validation** | pandera schemas run on every load: allowed values, age and household ranges, **one survey year per country**, unique respondent IDs per country, ≥ 23,000 rows | runs automatically in `make data` |
| **Quality gates** | Versioned thresholds in `mlops/quality_gates.yaml`. CI fails, and nothing is published, if any metric regresses | `make gate` |
| **CI/CD** | `ci.yml` (lint, tests, real-data pipeline, gates) · `release.yml` retrains, re-checks the gates (including a **fairness floor on worst-country ROC-AUC**), then builds and pushes the image to GitHub Container Registry | GitHub Actions tab |
| **Serving observability** | Prometheus `/metrics`; every scored respondent logged to `logs/predictions.jsonl` | `curl localhost:8000/metrics` |
| **Drift monitoring** | `make monitor`: PSI on demographics, country mix and score vs a training reference. Exit code 2 on drift | `python scripts/replay_traffic.py --fresh --country Kenya && make monitor` |
| **Model card** | Intended use, data, metrics, limitations and risks | [`MODEL_CARD.md`](MODEL_CARD.md) |

**Drift monitoring, demonstrated on real data** (`scripts/replay_traffic.py`):

| Traffic replayed | Mean score | Verdict |
|---|---|---|
| 1,500 real respondents from all four countries | 0.139 → 0.137 | ✅ stable on every signal |
| 1,500 real respondents from **Kenya only** | 0.139 → **0.247** | 🚨 drift: country mix (PSI 6.9), job type and score |

A 4-country model deployed for one market needs re-validation, and the monitor says so.

![Drift report](reports/drift_report.png)
*Drift report from the drift scenario above (green = stable, amber = watch, red = drift).*

## 9. Reproducing the project
```bash
git clone https://github.com/Calvin-Gacheru/financial-inclusion-east-africa.git
cd financial-inclusion-east-africa
python -m venv .venv && source .venv/bin/activate
make install          # package + dev tools
make all              # data → train → insights (≈1 min on a laptop)
make test             # unit + API tests
jupyter lab notebooks/financial_inclusion_analysis.ipynb
```
| Make target | What it does |
|---|---|
| `make data` | Download and verify the survey file |
| `make train` | Model comparison, test evaluation, figures, `models/inclusion_model.joblib` |
| `make insights` | Gaps, odds ratios, near-banked analysis |
| `make serve` / `make docker` | Run the API locally / in a container |

## 10. Project structure
```
├── src/finclusion/
│   ├── data.py         download, checksum, cleaning
│   ├── train.py        CV model comparison, threshold, evaluation, importance
│   ├── insights.py     Wilson CIs, logistic regression, marginal effects, near-banked
│   ├── api.py          FastAPI service (+ /metrics, prediction logging)
│   ├── validate.py     pandera data-validation schema
│   ├── tracking.py     MLflow experiment tracking + model registry
│   ├── drift.py        PSI drift statistics + prediction logging
│   ├── monitoring.py   production drift report (`make monitor`)
│   └── quality_gate.py CI quality gates (`make gate`)
├── scripts/replay_traffic.py   replays real held-out data through the API (monitoring demo)
├── notebooks/          executed analysis notebook
├── reports/            metrics, figures, drift report
├── mlops/quality_gates.yaml    versioned metric thresholds
├── dvc.yaml            reproducible pipeline (`dvc repro`)
├── tests/              unit, API, validation and MLOps tests
├── .github/workflows/  ci.yml (lint → tests → real-data pipeline → gates) · release.yml (image → GHCR)
├── MODEL_CARD.md · Dockerfile · Makefile · pyproject.toml
```

## 11. Testing and CI
- `pytest` covers cleaning, Wilson intervals (checked against textbook values), group rates, model training and API validation. The tests use a few hand-built rows in the survey schema so they run offline in seconds.
- GitHub Actions runs `ruff`, then the tests, then **the full pipeline on the real data**, and uploads `reports/` as a build artifact.

**MLOps tests** cover data validation (clean data passes, and bad categories, ranges and sizes are rejected with readable errors), PSI drift maths, prediction logging, the Prometheus `/metrics` endpoint and the quality-gate logic.

## 12. Limitations and future work
- **Associations, not causes.** Income isn't in the data and probably drives both education and banking.
- **Dated data (2016–2018).** Digital banking has grown since, so current rates are higher.
- **Country and survey year are confounded**, and Uganda's sample is small.
- **Missing variables**: ID ownership, income, mobile-money use and savings-group membership would sharpen both the gap analysis and the model.
- **Next steps:** add Global Findex 2021/2024 country indicators to track change over time, test interactions (gender × country), and run fairness audits of the model across groups.

## 13. References
- Zindi & FSD Africa, *Financial Inclusion in Africa* challenge dataset (FinScope 2016–2018).
- World Bank, *The Global Findex Database 2021*.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA*.

---
**Author:** Calvin Gacheru · Licence: MIT (code). Data belongs to its original publishers.
