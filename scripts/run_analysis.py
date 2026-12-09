from __future__ import annotations

import importlib.metadata
import json
import math
import os
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as sp_stats


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
TAB_DIR = OUTPUT_DIR / "tables"
DATA_OUT_DIR = OUTPUT_DIR / "data"

MAIN_IDS = [
    "M001",
    "M002",
    "M003",
    "M004",
    "M036",
    "M037",
    "M038",
    "M039",
    "M040",
    "M041",
    "M043",
    "M044",
    "M045",
    "M050",
    "M055",
    "M056",
    "M057",
    "M058",
    "M060",
    "M061",
    "M062",
    "M064",
]

DENSITY_IDS = [
    "M037",
    "M038",
    "M039",
    "M041",
    "M043",
    "M044",
    "M045",
    "M050",
    "M056",
    "M057",
    "M058",
    "M060",
    "M061",
    "M064",
]

NITROGEN_IDS = [
    "M002",
    "M003",
    "M004",
    "M037",
    "M045",
    "M050",
    "M055",
    "M057",
    "M058",
    "M061",
    "M064",
]

GENOTYPE_STUDIES = {"M002", "M003", "M037", "M038", "M043", "M044", "M055", "M056", "M060", "M062"}
LOW_PRIORITY_IDS = {"M036", "M040"}


def ensure_dirs() -> None:
    for path in [TAB_DIR, DATA_OUT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).replace("\xa0", " ").strip()
    return "" if text.lower() in {"nan", "none"} else text


def parse_numeric(value: object, density: bool = False) -> float:
    text = clean_text(value)
    if text in {"", "-", "—", "无", "未提供", "优化"}:
        return np.nan
    # Remove thousands separators before extracting the leading number. Without
    # this step, "~66,675" would be parsed as 66 and then incorrectly rescaled.
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    match = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return np.nan
    number = float(match[0])
    if density and abs(number) < 1000:
        number *= 10000.0
    return number


def parse_genotype_label(label: str) -> str:
    text = clean_text(label)
    if not text:
        return ""
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\b\d{4}\b", "", text)
    text = re.sub(r"\d{4}s", "", text)
    text = re.sub(r"\d+(?:\.\d+)?k株/ha", "", text, flags=re.I)
    text = re.sub(r"\d+(?:\.\d+)?\s*plants/ha", "", text, flags=re.I)
    text = re.sub(r"\d+(?:\.\d+)?kgN/ha", "", text, flags=re.I)
    text = re.sub(r"N\d+(?:\.\d+)?", "", text, flags=re.I)
    text = re.sub(r"D\d+(?:\.\d+)?", "", text, flags=re.I)
    text = re.sub(r"[+×x/]", " ", text)
    text = re.sub(r"\b(PD|T|C|A|B)\d+\b", "", text)
    text = re.sub(r"\b(LN|MN|HN|NN)\b", "", text)
    text = re.sub(r"\b(第一季|第二季|不施氮|不施肥|最低密度|传统密度|对照密度|对照)\b", "", text)
    text = re.sub(r"\s+", " ", text).strip(" -_")
    if re.fullmatch(r"[A-Z]?\d+(?:\.\d+)?", text, flags=re.I):
        return ""
    if text.startswith(("D", "PD", "T", "A1B", "A2B")):
        return ""
    return text


def extract_mode_code(label: str) -> str:
    text = clean_text(label)
    match = re.match(r"(A\d+)", text)
    return match.group(1) if match else ""


def extract_release_year(label: str) -> float:
    text = clean_text(label)
    if not text:
        return np.nan
    if "1950s" in text:
        return 1950.0
    match = re.search(r"(19\d{2}|20\d{2})", text)
    return float(match.group(1)) if match else np.nan


def climate_macro(text: str) -> str:
    t = clean_text(text)
    if any(k in t for k in ["干旱", "半干旱", "地中海"]):
        return "Arid/semi-arid"
    if any(k in t for k in ["亚热带", "热带", "高原季风"]):
        return "Subtropical/tropical"
    if any(k in t for k in ["温带", "暖温带", "冷温带", "大陆性", "季风", "海洋性", "雨养春玉米区"]):
        return "Temperate"
    return "Mixed/unclear"


def soil_macro(text: str) -> str:
    t = clean_text(text)
    if any(k in t for k in ["黑土", "黑垆土", "黑钙土"]):
        return "Black/fertile"
    if any(k in t for k in ["砂", "沙"]):
        return "Sandy"
    if any(k in t for k in ["黏", "粘"]):
        return "Clayey"
    if any(k in t for k in ["红壤", "黄壤", "棕壤"]):
        return "Red/yellow/brown"
    if any(k in t for k in ["壤", "冲积土"]):
        return "Loam/alluvial"
    return "Mixed/unclear"


def density_bin(value: float) -> str:
    if pd.isna(value):
        return "Unreported"
    value_k = value / 1000.0
    if value_k < 60:
        return "<60k"
    if value_k < 75:
        return "60-75k"
    if value_k < 90:
        return "75-90k"
    return ">=90k"


def n_rate_bin(value: float) -> str:
    if pd.isna(value):
        return "Unreported"
    if value < 150:
        return "<150"
    if value < 225:
        return "150-224"
    if value < 300:
        return "225-299"
    return ">=300"


def load_workbook() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    workbook = next(DATA_DIR.glob("*.xlsx"))
    xl = pd.ExcelFile(workbook)
    info = pd.read_excel(workbook, sheet_name=xl.sheet_names[0])
    trt = pd.read_excel(workbook, sheet_name=xl.sheet_names[1])
    ctrl = pd.read_excel(workbook, sheet_name=xl.sheet_names[2])
    return info, trt, ctrl


def build_arm_table(info: pd.DataFrame, trt: pd.DataFrame, ctrl: pd.DataFrame) -> pd.DataFrame:
    info = info.rename(
        columns={
            "ID": "study_id",
            "Authors": "authors",
            "Year": "year",
            "Title": "title",
            "Journal": "journal",
            "DOI": "doi",
            "Country": "country",
            "Climate_Zone": "climate_zone",
            "Soil_Type": "soil_type",
        }
    )

    common = {
        "ID": "study_id",
        "Treatment_Type": "treatment_type",
        "Treatment_Level": "arm_label",
        "Control_Description": "arm_label",
        "N_Rate (kg/ha)": "n_rate_raw",
        "Plant_Density(plants/ha)": "density_raw",
        "Mulching": "mulching",
        "Irrigation_Amount (mm)": "irrigation_raw",
        "Straw_Return": "straw_return",
        "Straw_Mode": "straw_mode",
        "Straw_Amount(kg/ha)": "straw_amount_raw",
        "Replicates": "replicates_raw",
        "Yield_Mean(kg/ha)": "yield_mean_raw",
        "Yield_SD": "yield_sd_raw",
        "Yield_SE": "yield_se_raw",
        "n": "n_raw",
        "WUE_Mean": "wue_mean_raw",
        "WUE_SD": "wue_sd_raw",
        "NUE_Mean": "nue_mean_raw",
        "NUE_SD": "nue_sd_raw",
        "Soil_OM_Mean (g/kg)": "soil_om_mean_raw",
        "Soil_OM_SD": "soil_om_sd_raw",
        "备注": "note",
    }

    trt = trt.rename(columns=common)
    ctrl = ctrl.rename(columns=common)
    trt["arm_source"] = "treatment"
    ctrl["arm_source"] = "control"
    ctrl["treatment_type"] = "Control"

    needed = set(common.values()) | {"arm_source", "treatment_type"}
    for frame in [trt, ctrl]:
        for col in needed:
            if col not in frame.columns:
                frame[col] = np.nan

    arm_cols = [
        "study_id",
        "treatment_type",
        "arm_label",
        "n_rate_raw",
        "density_raw",
        "mulching",
        "irrigation_raw",
        "straw_return",
        "straw_mode",
        "straw_amount_raw",
        "replicates_raw",
        "yield_mean_raw",
        "yield_sd_raw",
        "yield_se_raw",
        "n_raw",
        "wue_mean_raw",
        "wue_sd_raw",
        "nue_mean_raw",
        "nue_sd_raw",
        "soil_om_mean_raw",
        "soil_om_sd_raw",
        "note",
        "arm_source",
    ]

    arms = pd.concat([trt[arm_cols], ctrl[arm_cols]], ignore_index=True)
    arms = arms.merge(info, on="study_id", how="left")
    arms["arm_uid"] = [f"A{i:04d}" for i in range(1, len(arms) + 1)]
    for col in ["arm_label", "treatment_type", "note", "authors", "title", "journal", "doi", "climate_zone", "soil_type"]:
        arms[col] = arms[col].map(clean_text)

    arms["n_rate"] = arms["n_rate_raw"].map(parse_numeric)
    arms["density"] = arms["density_raw"].map(lambda x: parse_numeric(x, density=True))
    arms["yield_mean"] = arms["yield_mean_raw"].map(parse_numeric)
    arms["yield_sd"] = arms["yield_sd_raw"].map(parse_numeric)
    arms["yield_se"] = arms["yield_se_raw"].map(parse_numeric)
    arms["n_obs"] = arms["n_raw"].map(parse_numeric)
    arms["replicates"] = arms["replicates_raw"].map(parse_numeric)
    arms["yield_n"] = arms["n_obs"].combine_first(arms["replicates"]).fillna(3.0)
    arms["nue_value"] = arms["nue_mean_raw"].map(parse_numeric)
    arms["nue_metric"] = arms["nue_mean_raw"].map(lambda x: clean_text(x).split(":")[0] if ":" in clean_text(x) else clean_text(x))
    arms["soil_om_mean"] = arms["soil_om_mean_raw"].map(parse_numeric)
    arms["soil_om_sd"] = arms["soil_om_sd_raw"].map(parse_numeric)
    arms["yield_sd"] = arms["yield_sd"].where(~arms["yield_sd"].isna(), arms["yield_se"] * np.sqrt(arms["yield_n"]))
    arms["yield_sd_imputed"] = arms["yield_sd"].isna().astype(int)
    arms["climate_macro"] = arms["climate_zone"].map(climate_macro)
    arms["soil_macro"] = arms["soil_type"].map(soil_macro)
    arms["genotype_label"] = arms["arm_label"].map(parse_genotype_label)
    arms["mode_code"] = arms["arm_label"].map(extract_mode_code)
    arms["release_year"] = arms["arm_label"].map(extract_release_year)
    arms["source_rank"] = np.where(arms["arm_source"].eq("control"), 0, 1)
    arms["priority_flag"] = np.where(arms["study_id"].isin(LOW_PRIORITY_IDS), "Extended-only", "Primary")

    combo_keys = ["study_id", "treatment_type", "genotype_label", "mode_code", "n_rate", "density", "arm_source"]
    arms["block"] = arms.groupby(combo_keys, dropna=False).cumcount()

    # Audit counts: how many arms enter the cleaned table and how many are
    # excluded for missing/invalid yield before SD imputation.
    n_arms_initial = int(len(arms))
    valid_yield_mask = arms["yield_mean"].gt(0)
    n_yield_missing = int((~valid_yield_mask).sum())

    valid = arms.loc[(arms["yield_sd"] > 0) & (arms["yield_mean"] > 0)]
    median_cv = float((valid["yield_sd"] / valid["yield_mean"]).median())
    cv_inlier_mask = valid["yield_sd"] / valid["yield_mean"] <= 1.0
    cv_outliers = int((~cv_inlier_mask).sum())
    sd_imputed_before = int(arms["yield_sd"].isna().sum())
    arms["yield_sd"] = arms["yield_sd"].where(~arms["yield_sd"].isna(), arms["yield_mean"] * median_cv)
    arms["yield_var"] = (arms["yield_sd"] ** 2) / (arms["yield_n"] * arms["yield_mean"] ** 2)
    inf_var_count = int(np.isinf(arms["yield_var"]).sum())
    nan_var_count = int(arms["yield_var"].isna().sum())
    arms["yield_var"] = arms["yield_var"].replace([np.inf, -np.inf], np.nan)
    arms["is_multi_genotype_study"] = arms["study_id"].isin(GENOTYPE_STUDIES).astype(int)

    metric_counts = (
        arms.loc[arms["nue_metric"].ne(""), "nue_metric"]
        .replace({"-": "Missing/undefined"})
        .value_counts()
        .rename_axis("metric")
        .reset_index(name="n")
    )
    metric_counts.to_csv(TAB_DIR / "nue_metric_inventory.csv", index=False, encoding="utf-8-sig")
    arms.to_csv(DATA_OUT_DIR / "arms_clean.csv", index=False, encoding="utf-8-sig")

    raw_density_numeric = arms["density_raw"].map(parse_numeric)
    cleaning_audit = {
        "n_arms": int(len(arms)),
        "n_arms_initial": n_arms_initial,
        "n_yield_missing_excluded": n_yield_missing,
        "yield_cv_median": median_cv,
        "yield_cv_above_1_count": cv_outliers,
        "yield_sd_imputed_count": sd_imputed_before,
        "yield_sd_imputed_fraction": float(sd_imputed_before / max(n_arms_initial, 1)),
        "yield_var_inf_replaced": inf_var_count,
        "yield_var_nan_remaining": int(arms["yield_var"].isna().sum()),
        "density_unit_scaled_count": int((raw_density_numeric.notna() & raw_density_numeric.abs().lt(1000)).sum()),
        "n_genotype_studies": int(arms.loc[arms["is_multi_genotype_study"].eq(1), "study_id"].nunique()),
    }
    with (OUTPUT_DIR / "cleaning_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(cleaning_audit, fh, ensure_ascii=False, indent=2)
    return arms


def aggregate_rows(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    keep = []
    for _, g in df.groupby(group_cols, dropna=False):
        g = g.sort_values(["source_rank", "yield_sd_imputed", "arm_uid"])
        keep.append(g.iloc[0])
    return pd.DataFrame(keep).reset_index(drop=True)


def build_density_contrasts(arms: pd.DataFrame) -> pd.DataFrame:
    df = arms.loc[arms["study_id"].isin(DENSITY_IDS) & arms["yield_mean"].gt(0) & arms["density"].notna()].copy()
    df["n_rate_group"] = df["n_rate"].fillna(-9999.0)
    df["genotype_group"] = df["genotype_label"].replace("", "__single__")
    df["mode_group"] = df["mode_code"].replace("", "__none__")
    group_cols = ["study_id", "block", "n_rate_group", "genotype_group", "mode_group"]
    df = aggregate_rows(df, group_cols + ["density"])

    rows = []
    for _, g in df.groupby(group_cols, dropna=False):
        if g["density"].nunique() < 2:
            continue
        baseline_density = g["density"].min()
        baseline = g.loc[g["density"].eq(baseline_density)].sort_values(["source_rank", "arm_uid"]).iloc[0]
        for _, arm in g.sort_values("density").iterrows():
            if arm["arm_uid"] == baseline["arm_uid"] or arm["density"] <= baseline_density:
                continue
            if pd.isna(arm["yield_var"]) or pd.isna(baseline["yield_var"]) or baseline["yield_mean"] <= 0:
                continue
            yi = math.log(arm["yield_mean"] / baseline["yield_mean"])
            vi = arm["yield_var"] + baseline["yield_var"]
            rows.append(
                {
                    "contrast_id": f"D{len(rows)+1:04d}",
                    "study_id": arm["study_id"],
                    "contrast_family": "density",
                    "arm_uid_t": arm["arm_uid"],
                    "arm_uid_c": baseline["arm_uid"],
                    "treatment_type": arm["treatment_type"],
                    "genotype_label": arm["genotype_label"],
                    "release_year": arm["release_year"],
                    "multi_genotype": arm["is_multi_genotype_study"],
                    "year": arm["year"],
                    "country": arm["country"],
                    "climate_macro": arm["climate_macro"],
                    "soil_macro": arm["soil_macro"],
                    "target_density": arm["density"],
                    "baseline_density": baseline["density"],
                    "delta_density": arm["density"] - baseline["density"],
                    "target_n_rate": arm["n_rate"],
                    "baseline_n_rate": baseline["n_rate"],
                    "yield_t": arm["yield_mean"],
                    "yield_c": baseline["yield_mean"],
                    "yi": yi,
                    "vi": vi,
                    "var_log_t": arm["yield_var"],
                    "var_log_c": baseline["yield_var"],
                    "var_mean_t": arm["yield_sd"] ** 2 / arm["yield_n"],
                    "var_mean_c": baseline["yield_sd"] ** 2 / baseline["yield_n"],
                    "sd_imputed_t": int(arm["yield_sd_imputed"]),
                    "sd_imputed_c": int(baseline["yield_sd_imputed"]),
                }
            )
    density_df = pd.DataFrame(rows)
    density_df["target_density_bin"] = density_df["target_density"].map(density_bin)
    density_df["target_n_bin"] = density_df["target_n_rate"].map(n_rate_bin)
    density_df["delta_density_10k"] = density_df["delta_density"] / 10000.0
    density_df["target_n_100"] = density_df["target_n_rate"] / 100.0
    density_df["target_density_10k"] = density_df["target_density"] / 10000.0
    density_df.to_csv(DATA_OUT_DIR / "density_contrasts.csv", index=False, encoding="utf-8-sig")
    return density_df


def build_nitrogen_contrasts(arms: pd.DataFrame) -> pd.DataFrame:
    df = arms.loc[arms["study_id"].isin(NITROGEN_IDS) & arms["yield_mean"].gt(0) & arms["n_rate"].notna()].copy()
    df["density_group"] = df["density"].fillna(-9999.0)
    df["genotype_group"] = df["genotype_label"].replace("", "__single__")
    df["mode_group"] = df["mode_code"].replace("", "__none__")
    group_cols = ["study_id", "block", "density_group", "genotype_group", "mode_group"]
    df = aggregate_rows(df, group_cols + ["n_rate"])

    rows = []
    for _, g in df.groupby(group_cols, dropna=False):
        if g["n_rate"].nunique() < 2:
            continue
        baseline_n = g["n_rate"].min()
        baseline = g.loc[g["n_rate"].eq(baseline_n)].sort_values(["source_rank", "arm_uid"]).iloc[0]
        for _, arm in g.sort_values("n_rate").iterrows():
            if arm["arm_uid"] == baseline["arm_uid"] or arm["n_rate"] <= baseline_n:
                continue
            if pd.isna(arm["yield_var"]) or pd.isna(baseline["yield_var"]) or baseline["yield_mean"] <= 0:
                continue
            delta_n = arm["n_rate"] - baseline["n_rate"]
            yi = math.log(arm["yield_mean"] / baseline["yield_mean"])
            vi = arm["yield_var"] + baseline["yield_var"]
            rows.append(
                {
                    "contrast_id": f"N{len(rows)+1:04d}",
                    "study_id": arm["study_id"],
                    "contrast_family": "nitrogen",
                    "arm_uid_t": arm["arm_uid"],
                    "arm_uid_c": baseline["arm_uid"],
                    "treatment_type": arm["treatment_type"],
                    "genotype_label": arm["genotype_label"],
                    "release_year": arm["release_year"],
                    "multi_genotype": arm["is_multi_genotype_study"],
                    "year": arm["year"],
                    "country": arm["country"],
                    "climate_macro": arm["climate_macro"],
                    "soil_macro": arm["soil_macro"],
                    "target_n_rate": arm["n_rate"],
                    "baseline_n_rate": baseline["n_rate"],
                    "delta_n_rate": delta_n,
                    "target_density": arm["density"],
                    "baseline_density": baseline["density"],
                    "yield_t": arm["yield_mean"],
                    "yield_c": baseline["yield_mean"],
                    "yi": yi,
                    "vi": vi,
                    "yield_gain_abs": arm["yield_mean"] - baseline["yield_mean"],
                    "inp": (arm["yield_mean"] - baseline["yield_mean"]) / delta_n if delta_n > 0 else np.nan,
                    "var_log_t": arm["yield_var"],
                    "var_log_c": baseline["yield_var"],
                    "var_mean_t": arm["yield_sd"] ** 2 / arm["yield_n"],
                    "var_mean_c": baseline["yield_sd"] ** 2 / baseline["yield_n"],
                    "sd_imputed_t": int(arm["yield_sd_imputed"]),
                    "sd_imputed_c": int(baseline["yield_sd_imputed"]),
                }
            )
    nitrogen_df = pd.DataFrame(rows)
    nitrogen_df["target_density_bin"] = nitrogen_df["target_density"].map(density_bin)
    nitrogen_df["target_n_bin"] = nitrogen_df["target_n_rate"].map(n_rate_bin)
    nitrogen_df["delta_n_100"] = nitrogen_df["delta_n_rate"] / 100.0
    nitrogen_df["target_density_10k"] = nitrogen_df["target_density"] / 10000.0
    nitrogen_df["target_n_100"] = nitrogen_df["target_n_rate"] / 100.0
    nitrogen_df.to_csv(DATA_OUT_DIR / "nitrogen_contrasts.csv", index=False, encoding="utf-8-sig")
    return nitrogen_df


def contrast_covariance(df: pd.DataFrame, kind: str = "log") -> np.ndarray:
    """Covariance matrix for within-study contrasts from shared arm structure.

    Each contrast is y_i = arm_t - arm_c on either the log-yield scale or the
    incremental-N-productivity scale. The design matrix therefore encodes +1
    for the treatment arm and -1 for the baseline arm. Shared treatment arms,
    shared baselines and treatment/baseline role reversal are all handled with
    the correct sign, rather than adding covariance only for shared controls.
    """
    arm_ids = sorted(set(df["arm_uid_t"]) | set(df["arm_uid_c"]))
    arm_index = {uid: j for j, uid in enumerate(arm_ids)}
    design = np.zeros((len(df), len(arm_ids)), dtype=float)
    variances = np.zeros(len(arm_ids), dtype=float)
    prefix = "var_log" if kind == "log" else "var_mean"
    for i, (_, row) in enumerate(df.iterrows()):
        design[i, arm_index[row["arm_uid_t"]]] += 1.0
        design[i, arm_index[row["arm_uid_c"]]] -= 1.0
        variances[arm_index[row["arm_uid_t"]]] = float(row[f"{prefix}_t"])
        variances[arm_index[row["arm_uid_c"]]] = float(row[f"{prefix}_c"])
    cov = design @ np.diag(variances) @ design.T
    if kind == "inp":
        delta_n = df["delta_n_rate"].to_numpy(dtype=float)
        cov = cov / np.outer(delta_n, delta_n)
    return (cov + cov.T) / 2.0


def gls_aggregate(values: np.ndarray, cov: np.ndarray) -> tuple[float, float]:
    """Generalized-least-squares aggregation of correlated within-study effects."""
    values = np.asarray(values, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if len(values) == 1:
        return float(values[0]), float(cov[0, 0])
    precision = np.linalg.pinv(cov, rcond=1e-12, hermitian=True)
    ones = np.ones(len(values), dtype=float)
    denominator = float(ones @ precision @ ones)
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("Non-positive information in within-study GLS aggregation")
    weights = (precision @ ones) / denominator
    mean = float(weights @ values)
    variance = float(1.0 / denominator)
    return mean, variance


def aggregate_independent(df: pd.DataFrame, extra_group: list[str] | None = None) -> pd.DataFrame:
    """Aggregate contrasts to one GLS estimate per study (or study subgroup).

    Unlike diagonal-only inverse-variance aggregation, this uses the full
    contrast covariance matrix induced by shared treatment and baseline arms.
    """
    extra_group = extra_group or []
    group_cols = ["study_id"] + extra_group
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        cov = contrast_covariance(g, kind="log")
        yi, vi = gls_aggregate(g["yi"].to_numpy(dtype=float), cov)
        row = {"yi": yi, "vi": vi, "n_contrasts": int(len(g))}
        for col, value in zip(group_cols, keys if isinstance(keys, tuple) else (keys,)):
            row[col] = value
        rows.append(row)
    return pd.DataFrame(rows)


def random_effects_weighted_summary(values: np.ndarray, variances: np.ndarray) -> dict[str, float]:
    """DL summary across independent study aggregates within a management cell."""
    frame = pd.DataFrame({"yi": np.asarray(values, dtype=float), "vi": np.asarray(variances, dtype=float)})
    result = random_effects_summary(frame)
    return {"mean": result["mu"], "se": result["se"], "ci_low": result["ci_low"],
            "ci_high": result["ci_high"], "tau2": result["tau2"]}


def summarize_synergy_cells(nitrogen_df: pd.DataFrame) -> pd.DataFrame:
    """Two-stage study-aware summaries for each density x nitrogen cell.

    Contrasts are first aggregated within study using the appropriate full
    covariance matrix on either the lnRR or INP scale. Independent study
    aggregates are then combined with a DerSimonian--Laird random-effects model.
    """
    rows = []
    for (d_bin, n_bin), cell in nitrogen_df.groupby(["target_density_bin", "target_n_bin"]):
        study_rows = []
        for study_id, g in cell.groupby("study_id"):
            yi, vi = gls_aggregate(g["yi"].to_numpy(dtype=float), contrast_covariance(g, kind="log"))
            inp_g = g.loc[g["inp"].notna()].copy()
            inp, v_inp = gls_aggregate(
                inp_g["inp"].to_numpy(dtype=float), contrast_covariance(inp_g, kind="inp")
            )
            study_rows.append({"study_id": study_id, "yi": yi, "vi": vi, "inp": inp, "v_inp": v_inp})
        studies = pd.DataFrame(study_rows)
        y_summary = random_effects_weighted_summary(studies["yi"].to_numpy(), studies["vi"].to_numpy())
        inp_summary = random_effects_weighted_summary(studies["inp"].to_numpy(), studies["v_inp"].to_numpy())
        rows.append({
            "target_density_bin": d_bin,
            "target_n_bin": n_bin,
            "n": int(len(cell)),
            "k": int(studies["study_id"].nunique()),
            "mean_lnrr_weighted": y_summary["mean"],
            "se_lnrr_weighted": y_summary["se"],
            "tau2_lnrr": y_summary["tau2"],
            "yield_pct": (math.exp(y_summary["mean"]) - 1.0) * 100.0,
            "yield_pct_low": (math.exp(y_summary["ci_low"]) - 1.0) * 100.0,
            "yield_pct_high": (math.exp(y_summary["ci_high"]) - 1.0) * 100.0,
            "mean_inp_weighted": inp_summary["mean"],
            "se_inp_weighted": inp_summary["se"],
            "tau2_inp": inp_summary["tau2"],
            "inp_ci_low": inp_summary["ci_low"],
            "inp_ci_high": inp_summary["ci_high"],
        })
    return pd.DataFrame(rows)


def random_effects_summary(df: pd.DataFrame) -> dict[str, float]:
    """DerSimonian–Laird random-effects summary on study-aggregated contrasts.

    Reports the conventional inverse-variance pooled mean with its 95% CI,
    the between-study variance τ², I² and H² heterogeneity statistics, the
    Cochran Q statistic with degrees of freedom and p-value, and an
    approximate 95% prediction interval (±1.96 × sqrt(τ² + SE²)).
    """
    yi = df["yi"].to_numpy(dtype=float)
    vi = df["vi"].to_numpy(dtype=float)
    wi = 1.0 / vi
    mu_fixed = float(np.sum(wi * yi) / np.sum(wi))
    q = float(np.sum(wi * (yi - mu_fixed) ** 2))
    df_q = max(len(df) - 1, 1)
    c = float(np.sum(wi) - (np.sum(wi**2) / np.sum(wi)))
    tau2 = max((q - df_q) / c, 0.0) if c > 0 else 0.0
    wi_star = 1.0 / (vi + tau2)
    mu = float(np.sum(wi_star * yi) / np.sum(wi_star))
    se = math.sqrt(1.0 / np.sum(wi_star))
    i2 = max((q - df_q) / q, 0.0) * 100.0 if q > 0 else 0.0
    h2 = float(q / df_q) if df_q > 0 else float("nan")
    q_p = float(sp_stats.chi2.sf(q, df_q)) if df_q > 0 else float("nan")
    pi_se = math.sqrt(tau2 + se**2)
    return {
        "k": int(len(df)),
        "mu": mu,
        "se": float(se),
        "ci_low": float(mu - 1.96 * se),
        "ci_high": float(mu + 1.96 * se),
        "tau2": float(tau2),
        "i2": float(i2),
        "h2": h2,
        "q": q,
        "q_df": int(df_q),
        "q_p": q_p,
        "pi_low": float(mu - 1.96 * pi_se),
        "pi_high": float(mu + 1.96 * pi_se),
        "response_pct": (math.exp(mu) - 1.0) * 100.0,
        "response_pct_ci_low": (math.exp(mu - 1.96 * se) - 1.0) * 100.0,
        "response_pct_ci_high": (math.exp(mu + 1.96 * se) - 1.0) * 100.0,
        "response_pct_pi_low": (math.exp(mu - 1.96 * pi_se) - 1.0) * 100.0,
        "response_pct_pi_high": (math.exp(mu + 1.96 * pi_se) - 1.0) * 100.0,
    }


def subgroup_meta(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    indep = aggregate_independent(df, [group_col])
    for group_value, g in indep.groupby(group_col):
        stats = random_effects_summary(g)
        stats[group_col] = group_value
        stats["response_pct"] = (math.exp(stats["mu"]) - 1.0) * 100.0
        stats["response_pct_low"] = (math.exp(stats["ci_low"]) - 1.0) * 100.0
        stats["response_pct_high"] = (math.exp(stats["ci_high"]) - 1.0) * 100.0
        rows.append(stats)
    return pd.DataFrame(rows)


def fit_meta_regression(df: pd.DataFrame, formula: str) -> tuple[object, float, dict[str, float]]:
    """Weighted meta-regression with study-clustered robust covariance.

    Returns the robust-fitted model, the between-study variance τ² used for
    inverse-variance weighting, and a dict containing the in-sample weighted
    contrast-level R² plus the model's contrast and study counts.
    """
    tau2_total = random_effects_summary(aggregate_independent(df))["tau2"]
    tau2 = tau2_total
    data = df.copy()
    data["meta_w"] = 1.0 / (data["vi"] + tau2)
    base = smf.wls(formula, data=data, weights=data["meta_w"], missing="drop")
    fitted = base.fit()
    groups = data.loc[base.data.row_labels, "study_id"]
    robust = fitted.get_robustcov_results(cov_type="cluster", groups=groups)
    # Report the actual WLS in-sample coefficient of determination. It is a
    # contrast-level weighted fit statistic, not an independently estimated
    # reduction in between-study tau^2.
    r2_wls = float(fitted.rsquared) if hasattr(fitted, "rsquared") else float("nan")
    model_rows = base.data.row_labels
    heterogeneity = {
        "tau2_weighting": float(tau2_total),
        "r2_wls": r2_wls,
        "r2_type": "in-sample weighted contrast-level R-squared",
        "n_contrasts": int(len(model_rows)),
        "k_studies": int(data.loc[model_rows, "study_id"].nunique()),
    }
    return robust, tau2, heterogeneity


def coeff_table(model: object) -> pd.DataFrame:
    ci = model.conf_int()
    terms = getattr(model.params, "index", None)
    if terms is None:
        terms = model.model.exog_names
    return pd.DataFrame(
        {
            "term": list(terms),
            "estimate": np.asarray(model.params),
            "std_err": np.asarray(model.bse),
            "ci_low": np.asarray(ci)[:, 0],
            "ci_high": np.asarray(ci)[:, 1],
            "p_value": np.asarray(model.pvalues),
        }
    )


def egger_test(df: pd.DataFrame, level: str = "study") -> dict[str, float]:
    """Egger regression test for funnel-plot asymmetry.

    By default operates at the study-aggregated level (``level="study"``) so
    that independence assumptions are respected; one study contributes one
    effect size. The contrast-level variant is retained for sensitivity.
    """
    if level == "study":
        data = aggregate_independent(df).copy()
    else:
        data = df.copy()
    data["precision"] = 1.0 / np.sqrt(data["vi"])
    data["std_effect"] = data["yi"] / np.sqrt(data["vi"])
    model = smf.ols("std_effect ~ precision", data=data).fit()
    return {
        "level": level,
        "k": int(len(data)),
        "intercept": float(model.params.get("Intercept", np.nan)),
        "intercept_p": float(model.pvalues.get("Intercept", np.nan)),
        "slope": float(model.params.get("precision", np.nan)),
    }


def leave_one_study_out(df: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-study-out sensitivity analysis.

    For each study, refits the random-effects pooled mean on the
    study-aggregated subset excluding that study. Reports the
    back-transformed percentage yield response and 95% CI.
    """
    rows: list[dict] = []
    for sid in sorted(df["study_id"].unique()):
        subset = df.loc[df["study_id"].ne(sid)]
        if subset["study_id"].nunique() < 2:
            continue
        stats = random_effects_summary(aggregate_independent(subset))
        stats["dropped_study"] = sid
        stats["response_pct"] = (math.exp(stats["mu"]) - 1.0) * 100.0
        stats["response_pct_low"] = (math.exp(stats["ci_low"]) - 1.0) * 100.0
        stats["response_pct_high"] = (math.exp(stats["ci_high"]) - 1.0) * 100.0
        rows.append(stats)
    return pd.DataFrame(rows)


def build_inventory(info: pd.DataFrame, density_df: pd.DataFrame, nitrogen_df: pd.DataFrame, arms: pd.DataFrame) -> pd.DataFrame:
    base = info.rename(columns={"ID": "study_id", "Authors": "authors", "Year": "year", "Journal": "journal", "DOI": "doi"}).copy()
    contributing_ids = set(density_df["study_id"]) | set(nitrogen_df["study_id"])
    base["topic_relevant"] = base["study_id"].isin(MAIN_IDS)
    base["contrast_contributor"] = base["study_id"].isin(contributing_ids)
    base["density_model"] = base["study_id"].isin(density_df["study_id"].unique())
    base["nitrogen_model"] = base["study_id"].isin(nitrogen_df["study_id"].unique())
    treatment_counts = arms.loc[arms["arm_source"].eq("treatment")].groupby("study_id").size()
    base["treatment_arm_count"] = base["study_id"].map(treatment_counts).fillna(0).astype(int)
    base["screening_status"] = np.select(
        [base["contrast_contributor"], base["topic_relevant"]],
        ["Contrast contributor", "Candidate; no eligible contrast"],
        default="Excluded by topic/baseline criteria",
    )
    base["contrast_count_density"] = base["study_id"].map(density_df["study_id"].value_counts()).fillna(0).astype(int)
    base["contrast_count_n"] = base["study_id"].map(nitrogen_df["study_id"].value_counts()).fillna(0).astype(int)
    base["climate_macro"] = base["Climate_Zone"].map(climate_macro)
    base["soil_macro"] = base["Soil_Type"].map(soil_macro)
    return base


def main() -> None:
    ensure_dirs()
    info, trt, ctrl = load_workbook()
    arms = build_arm_table(info, trt, ctrl)
    density_df = build_density_contrasts(arms)
    nitrogen_df = build_nitrogen_contrasts(arms)

    density_overall = random_effects_summary(aggregate_independent(density_df))
    nitrogen_overall = random_effects_summary(aggregate_independent(nitrogen_df))
    density_subgroup = subgroup_meta(density_df, "target_n_bin")
    nitrogen_subgroup = subgroup_meta(nitrogen_df, "target_density_bin")
    density_formula = "yi ~ delta_density_10k + I(delta_density_10k**2) + target_n_100 + multi_genotype"
    nitrogen_formula = "yi ~ delta_n_100 + I(delta_n_100**2) + target_density_10k + multi_genotype"
    density_model, density_tau2, density_het = fit_meta_regression(density_df, density_formula)
    nitrogen_model, nitrogen_tau2, nitrogen_het = fit_meta_regression(nitrogen_df, nitrogen_formula)

    coeff_table(density_model).to_csv(TAB_DIR / "density_model_coefficients.csv", index=False, encoding="utf-8-sig")
    coeff_table(nitrogen_model).to_csv(TAB_DIR / "nitrogen_model_coefficients.csv", index=False, encoding="utf-8-sig")
    density_subgroup.to_csv(TAB_DIR / "density_subgroup_by_n.csv", index=False, encoding="utf-8-sig")
    nitrogen_subgroup.to_csv(TAB_DIR / "nitrogen_subgroup_by_density.csv", index=False, encoding="utf-8-sig")
    build_inventory(info, density_df, nitrogen_df, arms).to_csv(TAB_DIR / "study_inventory.csv", index=False, encoding="utf-8-sig")

    # Leave-one-study-out sensitivity.
    density_loo = leave_one_study_out(density_df)
    nitrogen_loo = leave_one_study_out(nitrogen_df)
    density_loo.to_csv(TAB_DIR / "density_leave_one_study_out.csv", index=False, encoding="utf-8-sig")
    nitrogen_loo.to_csv(TAB_DIR / "nitrogen_leave_one_study_out.csv", index=False, encoding="utf-8-sig")

    # Egger test at both levels (study-aggregated is the headline result).
    egger_density_study = egger_test(density_df, level="study")
    egger_nitrogen_study = egger_test(nitrogen_df, level="study")
    egger_density_contrast = egger_test(density_df, level="contrast")
    egger_nitrogen_contrast = egger_test(nitrogen_df, level="contrast")


    # Study-aware cell summaries. No single "best" cell is imposed: yield and
    # INP are reported jointly, with a Pareto non-dominated set for transparency.
    synergy = summarize_synergy_cells(nitrogen_df)
    synergy.to_csv(TAB_DIR / "synergy_window_summary.csv", index=False, encoding="utf-8-sig")
    eligible = synergy.loc[synergy["n"] >= 3].copy()
    pareto_rows = []
    for idx, row in eligible.iterrows():
        others = eligible.drop(index=idx)
        dominated = ((others["yield_pct"] >= row["yield_pct"]) & (others["mean_inp_weighted"] >= row["mean_inp_weighted"])
                     & ((others["yield_pct"] > row["yield_pct"]) | (others["mean_inp_weighted"] > row["mean_inp_weighted"]))).any()
        if not dominated:
            pareto_rows.append(row.to_dict())

    contributing_ids = set(density_df["study_id"]) | set(nitrogen_df["study_id"])
    contributing_info = info.loc[info["ID"].isin(contributing_ids)]
    candidate_arms = arms.loc[arms["study_id"].isin(MAIN_IDS)]

    def complete_case_summary(df: pd.DataFrame) -> dict:
        subset = df.loc[df["sd_imputed_t"].eq(0) & df["sd_imputed_c"].eq(0)]
        if subset["study_id"].nunique() < 2:
            return {"n_contrasts": int(len(subset)), "k_studies": int(subset["study_id"].nunique())}
        result = random_effects_summary(aggregate_independent(subset))
        result["n_contrasts"] = int(len(subset))
        return result

    density_complete_case = complete_case_summary(density_df)
    nitrogen_complete_case = complete_case_summary(nitrogen_df)
    software = {
        "python": platform.python_version(),
        **{pkg: importlib.metadata.version(pkg) for pkg in
           ("pandas", "numpy", "scipy", "statsmodels", "matplotlib", "seaborn")},
    }

    summary = {
        "screening": {
            "workbook_studies": int(info["ID"].nunique()),
            "treatment_rows": int(len(trt)),
            "control_rows": int(len(ctrl)),
            "candidate_studies": int(candidate_arms["study_id"].nunique()),
            "candidate_treatment_arms": int((candidate_arms["arm_source"] == "treatment").sum()),
            "unique_contrast_studies": int(len(contributing_ids)),
            "contrast_studies_china": int(contributing_info["Country"].astype(str).str.startswith("中国").sum()),
            "contrast_studies_serbia": int(contributing_info["Country"].astype(str).str.contains("塞尔维亚").sum()),
            "density_contrast_count": int(len(density_df)),
            "density_studies": int(density_df["study_id"].nunique()),
            "nitrogen_contrast_count": int(len(nitrogen_df)),
            "nitrogen_studies": int(nitrogen_df["study_id"].nunique()),
        },
        "density_overall": density_overall,
        "density_response_pct": (math.exp(density_overall["mu"]) - 1.0) * 100.0,
        "nitrogen_overall": nitrogen_overall,
        "nitrogen_response_pct": (math.exp(nitrogen_overall["mu"]) - 1.0) * 100.0,
        "density_tau2": density_tau2,
        "nitrogen_tau2": nitrogen_tau2,
        "density_regression_fit": density_het,
        "nitrogen_regression_fit": nitrogen_het,
        "egger_density_study": egger_density_study,
        "egger_nitrogen_study": egger_nitrogen_study,
        "egger_density_contrast": egger_density_contrast,
        "egger_nitrogen_contrast": egger_nitrogen_contrast,
        "leave_one_study_out": {
            "density_range_pct": [
                float(density_loo["response_pct"].min()),
                float(density_loo["response_pct"].max()),
            ] if not density_loo.empty else None,
            "nitrogen_range_pct": [
                float(nitrogen_loo["response_pct"].min()),
                float(nitrogen_loo["response_pct"].max()),
            ] if not nitrogen_loo.empty else None,
        },
        "complete_case_sensitivity": {
            "density": density_complete_case,
            "nitrogen": nitrogen_complete_case,
        },
        "pareto_windows": pareto_rows,
        "software": software,
        "aggregation": "within-study GLS with full shared-arm covariance; DerSimonian-Laird across studies",
    }
    with (OUTPUT_DIR / "results_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
