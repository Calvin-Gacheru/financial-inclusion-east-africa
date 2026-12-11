import json

import numpy as np
import pandas as pd
import pandera.errors
import pytest
import yaml

from finclusion import quality_gate
from finclusion.drift import drift_report, log_prediction, psi_categorical, psi_numeric, read_log
from finclusion.validate import validate_raw
from tests.test_finclusion import toy


def raw(n=300) -> pd.DataFrame:
    df = toy(n)
    df["bank_account"] = np.where(df.pop("has_bank_account") == 1, "Yes", "No")
    df["year"] = df["country"].map({"Kenya": 2018, "Rwanda": 2016, "Tanzania": 2017,
                                    "Uganda": 2018})
    return df


def test_validation_accepts_clean_rows():
    validate_raw(raw(), full_dataset=False)


def test_validation_rejects_bad_rows():
    bad = raw()
    bad.loc[0, "country"] = "Ghana"
    bad.loc[1, "age_of_respondent"] = 7
    bad.loc[2, "year"] = 2016            # Kenya/Uganda/Tanzania row with the wrong survey year
    bad.loc[2, "country"] = "Kenya"
    with pytest.raises(pandera.errors.SchemaErrors) as e:
        validate_raw(bad, full_dataset=False)
    msg = str(e.value)
    assert "Ghana" in msg and "age_of_respondent" in msg and "survey year" in msg


def test_validation_requires_full_dataset():
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_raw(raw(), full_dataset=True)


def test_psi_and_report():
    rng = np.random.default_rng(0)
    assert psi_numeric(rng.normal(size=4000), rng.normal(size=4000)) < 0.05
    assert psi_categorical(["Kenya"] * 50 + ["Uganda"] * 50, ["Kenya"] * 100) > 0.25
    ref = pd.DataFrame({"x": rng.normal(size=2000), "c": rng.choice(["u", "v"], 2000)})
    cur = pd.DataFrame({"x": rng.normal(2, 1, 500), "c": rng.choice(["u", "v"], 500)})
    rep = drift_report(ref, cur, ["x"], ["c"]).set_index("feature")
    assert rep.loc["x", "status"] == "drift" and rep.loc["c", "status"] == "stable"


def test_prediction_log_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "p.jsonl"))
    log_prediction({"country": "Kenya", "score": 0.25})
    assert read_log().country.tolist() == ["Kenya"]


def test_quality_gate(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({"per_country": {"Uganda": {"roc_auc": 0.8}}}))
    cfg = tmp_path / "g.yaml"
    cfg.write_text(yaml.safe_dump({"gates": [{"description": "u", "file": str(tmp_path / "m.json"),
                                              "metric": "per_country.Uganda.roc_auc",
                                              "op": ">=", "threshold": 0.85}]}))
    assert quality_gate.check(cfg)[0]["passed"] is False
