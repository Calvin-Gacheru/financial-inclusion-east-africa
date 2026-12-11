# Model Card: Bank-Account Ownership Propensity (East Africa)

| | |
|---|---|
| **Model** | Random forest classifier in a scikit-learn pipeline |
| **Version** | Registered in MLflow as `financial-inclusion-propensity` |
| **Owner** | Calvin Gacheru |
| **Code** | `src/finclusion/train.py` · `dvc.yaml` · `mlops/quality_gates.yaml` |

## Intended use
- **Primary use:** market sizing and outreach planning, i.e. estimating how many adults in a segment are banked or "near-banked".
- **Users:** banks, SACCOs, fintechs, NGOs and policy analysts.
- **Out of scope:** **any individual decision** (account opening, credit, eligibility, pricing). The inputs include protected attributes (gender, age, marital status), which are appropriate for measuring inclusion gaps but not for decisions about people.

## Training data
FinScope surveys (FSD network, via Zindi): 23,524 adults in Kenya (2018), Rwanda (2016), Tanzania (2017) and Uganda (2018); 14.1% banked. Verified by SHA-256 and validated on every run (allowed values, ranges, country-to-year consistency, unique IDs per country).

## Evaluation (held-out 20%, n = 4,705)
| Metric | Value |
|---|---|
| ROC-AUC | 0.867 |
| PR-AUC | 0.580 (base rate 0.141) |
| F1 at out-of-fold threshold 0.28 | 0.557 (precision 0.52, recall 0.60) |
| ROC-AUC by country | Tanzania 0.92 · Uganda 0.84 · Kenya 0.83 · Rwanda 0.82 |
| Calibration | mean prediction matches the actual banked rate in every country (e.g. Kenya 25.1% vs 25.1%) |

**Fairness gate:** CI fails if the worst-country ROC-AUC drops below 0.78.

## Limitations and risks
- 2016–2018 data. Current banking rates are higher.
- Country effects are confounded with survey year.
- The data has no income, ID or mobile-money variables, and misses concentrate among rural farmers and informal workers with primary education.

## Monitoring
Logged inputs and scores are compared with a training reference (PSI). Replaying a mix of real respondents is stable. Replaying Kenya only flags `country` (PSI 6.9), `job_type` and the score distribution (mean 0.14 → 0.25). That's a reminder that a 4-country model deployed for one market needs re-validation.
