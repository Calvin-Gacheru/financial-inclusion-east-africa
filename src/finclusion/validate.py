"""Data validation: the survey file must match the documented FinScope schema before training.

Checks column presence and types, allowed category values, numeric ranges, the target coding,
unique respondent IDs, the country-to-survey-year mapping and the expected size.
"""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column

SURVEY_YEARS = {"Kenya": 2018, "Rwanda": 2016, "Tanzania": 2017, "Uganda": 2018}

COLUMNS = {
    "country": Column(str, Check.isin(list(SURVEY_YEARS))),
    "year": Column(int, Check.isin([2016, 2017, 2018])),
    "uniqueid": Column(str),
    "bank_account": Column(str, Check.isin(["Yes", "No"])),
    "location_type": Column(str, Check.isin(["Rural", "Urban"])),
    "cellphone_access": Column(str, Check.isin(["Yes", "No"])),
    "household_size": Column(int, Check.in_range(1, 30)),
    "age_of_respondent": Column(int, Check.in_range(16, 100)),
    "gender_of_respondent": Column(str, Check.isin(["Female", "Male"])),
    "relationship_with_head": Column(str, Check.isin([
        "Head of Household", "Spouse", "Child", "Parent", "Other relative",
        "Other non-relatives"])),
    "marital_status": Column(str, Check.isin([
        "Married/Living together", "Single/Never Married", "Widowed", "Divorced/Seperated",
        "Dont know"])),
    "education_level": Column(str, Check.isin([
        "No formal education", "Primary education", "Secondary education",
        "Vocational/Specialised training", "Tertiary education", "Other/Dont know/RTA", "6"])),
    "job_type": Column(str, Check.isin([
        "Self employed", "Informally employed", "Farming and Fishing", "Remittance Dependent",
        "Other Income", "Formally employed Private", "No Income",
        "Formally employed Government", "Government Dependent",
        "Dont Know/Refuse to answer"])),
}

ROW_CHECKS = [
    Check(lambda df: df["year"].eq(df["country"].map(SURVEY_YEARS)),
          error="each country must come from its single FinScope survey year"),
    # uniqueid is only unique *within* a country (each survey numbers its own respondents).
    Check(lambda df: ~df.duplicated(["country", "uniqueid"]),
          error="duplicate respondent id within a country"),
]
DATASET_CHECKS = [Check(lambda df: len(df) >= 23_000, error="expected >= 23,000 respondents")]


def raw_schema(full_dataset: bool = True) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(COLUMNS, checks=ROW_CHECKS + (DATASET_CHECKS if full_dataset else []),
                              strict=True, coerce=False)


def validate_raw(df: pd.DataFrame, full_dataset: bool = True) -> pd.DataFrame:
    """Raises `pandera.errors.SchemaErrors` listing every problem found."""
    return raw_schema(full_dataset).validate(df, lazy=True)
