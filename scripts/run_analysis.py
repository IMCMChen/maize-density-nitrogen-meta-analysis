from __future__ import annotations

import importlib.metadata
import json
import math
import os
import platform
import re
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from matplotlib import patches
from scipy import stats as sp_stats


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
FIG_DIR = OUTPUT_DIR / "figures"
TAB_DIR = OUTPUT_DIR / "tables"
DATA_OUT_DIR = OUTPUT_DIR / "data"
# Replaced Windows-specific hard-coded style path with an environment-variable
# lookup so the script remains reproducible on any platform. When unset, the
# script falls back to the built-in `apply_style()` defaults.
STYLE_PATH = Path(os.environ.get("PAPER1_STYLE_PATH", ""))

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

PALETTE = {
    "blue": "#0F4C81",
    "orange": "#E67E22",
    "green": "#2A9D8F",
    "red": "#C0392B",
    "gold": "#C8A13D",
    "slate": "#465A69",
}


def apply_style() -> None:
    if STYLE_PATH and STYLE_PATH.is_file():
        plt.style.use(str(STYLE_PATH))
    sns.set_theme(style="ticks", context="paper", font_scale=1.05)
    # Okabe-Ito colorblind-safe palette; user overrides below for figure-specific uses.
    okabe_ito = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=okabe_ito)
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    # Elsevier font-embedding requirements: Type 1/TrueType subset embedding.
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    # Elsevier line-width requirements: axes >=0.5pt, lines >=1pt.
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["grid.linewidth"] = 0.5
    plt.rcParams["lines.linewidth"] = 1.6
    # Uniform font-size system across all figures.
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 9


def ensure_dirs() -> None:
    for path in [FIG_DIR, TAB_DIR, DATA_OUT_DIR]:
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


def weighted_mean(values: Iterable[float], weights: Iterable[float]) -> float:
    values_arr = np.asarray(list(values), dtype=float)
    weights_arr = np.asarray(list(weights), dtype=float)
    return float(np.sum(values_arr * weights_arr) / np.sum(weights_arr))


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


def add_panel_captions(fig: plt.Figure, axes: Iterable[plt.Axes], captions: list[str], y: float = -0.18) -> None:
    for idx, (ax, caption) in enumerate(zip(axes, captions)):
        ax.text(0.5, y, f"({chr(97 + idx)}) {caption}", transform=ax.transAxes, ha="center", va="top", fontsize=10.2)


def make_workflow_figure(density_df: pd.DataFrame, nitrogen_df: pd.DataFrame, info: pd.DataFrame, arms: pd.DataFrame) -> None:
    """PRISMA-style workbook flow with fixed grids and orthogonal connectors.

    All counts are computed from the candidate IDs and contrast tables. The
    layout uses wide boxes, short text blocks and only horizontal or vertical
    connectors so that no arrow crosses a box or runs diagonally.
    """
    candidate = arms.loc[arms["study_id"].isin(MAIN_IDS)]
    contributing_ids = set(density_df["study_id"]) | set(nitrogen_df["study_id"])
    included_info = info.loc[info["ID"].isin(contributing_ids)]
    n_china = int(included_info["Country"].astype(str).str.startswith("中国").sum())
    n_serbia = int(included_info["Country"].astype(str).str.contains("塞尔维亚").sum())
    n_workbook_studies = int(info["ID"].nunique())
    n_workbook_treatments = int((arms["arm_source"] == "treatment").sum())
    n_workbook_controls = int((arms["arm_source"] == "control").sum())
    n_candidate_studies = int(candidate["study_id"].nunique())
    n_candidate_treatments = int((candidate["arm_source"] == "treatment").sum())
    n_included_studies = len(contributing_ids)

    fig, ax = plt.subplots(figsize=(12.0, 8.4))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig_h_pt = 8.4 * 72.0

    blue_edge = PALETTE["blue"]
    gold_edge = PALETTE["gold"]
    slate = PALETTE["slate"]

    def add_box(x: float, y: float, w: float, h: float, title: str, lines: list[str],
                face: str = "#F6FAFD", edge: str = blue_edge) -> None:
        ax.add_patch(
            patches.FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.003,rounding_size=0.008",
                linewidth=1.25, edgecolor=edge, facecolor=face,
            )
        )
        # Vertically center the title + body block inside the box so that no
        # box carries a large empty band at its bottom.
        title_h = 12.2 * 1.32 / fig_h_pt
        body_line = 11.1 * 1.35 / fig_h_pt
        body_h = (len(lines) - 1) * body_line + 11.1 * 1.25 / fig_h_pt
        gap = 0.008
        block_h = title_h + gap + body_h
        block_top = y + (h + block_h) / 2
        cx = x + w / 2
        ax.text(cx, block_top, title, ha="center", va="top",
                fontsize=12.2, fontweight="bold", color="#111111")
        ax.text(cx, block_top - title_h - gap, chr(10).join(lines), ha="center", va="top",
                fontsize=11.1, color="#222222", linespacing=1.35)

    def add_arrow(start: tuple[float, float], end: tuple[float, float], color: str = slate) -> None:
        ax.add_patch(
            patches.FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=14,
                linewidth=1.35, color=color, connectionstyle="arc3,rad=0.0",
            )
        )

    # Fixed grid: wide central flow, separate exclusion column and two analysis
    # boxes. The bottom pair is placed symmetrically about the main-flow axis
    # so the T-junction lands on the combined centerline of the two models.
    main_x, main_w = 0.22, 0.43
    main_c = main_x + main_w / 2
    ex_x, ex_w = 0.74, 0.22
    id_y, id_h = 0.75, 0.15
    sc_y, sc_h = 0.51, 0.16
    inc_y, inc_h = 0.31, 0.14
    an_y, an_h = 0.055, 0.16
    den_w = nit_w = 0.28
    pair_gap = 0.04
    den_x = main_c - (den_w + pair_gap + nit_w) / 2
    nit_x = den_x + den_w + pair_gap
    den_c, nit_c = den_x + den_w / 2, nit_x + nit_w / 2

    for label, y in (("Identification", id_y + id_h / 2),
                     ("Screening", sc_y + sc_h / 2),
                     ("Included", inc_y + inc_h / 2),
                     ("Analyzed", an_y + an_h / 2)):
        ax.text(0.02, y, label, ha="left", va="center", fontsize=11.5,
                fontweight="bold", color="#555555")

    add_box(main_x, id_y, main_w, id_h, "Compiled workbook",
            [f"{n_workbook_studies} studies  |  24 countries",
             f"{n_workbook_treatments} treatment arms  |  {n_workbook_controls} control arms"])
    add_box(main_x, sc_y, main_w, sc_h, "Contrast-reconstruction candidates",
            [f"{n_candidate_studies} studies  |  {n_candidate_treatments} treatment arms",
             "Density, nitrogen or genotype manipulated"])
    add_box(ex_x, sc_y, ex_w, sc_h, "Excluded",
            [f"{n_workbook_studies - n_candidate_studies} studies",
             f"{n_workbook_treatments - n_candidate_treatments} treatment arms",
             "Topic/baseline criteria"], face="#FFF8EE", edge=gold_edge)

    add_box(main_x, inc_y, main_w, inc_h, "Unique contrast contributors",
            [f"{n_included_studies} studies across both models",
             f"{n_china} China  |  {n_serbia} Serbia"])
    add_box(ex_x, inc_y, ex_w, inc_h, "Excluded",
            [f"{n_candidate_studies - n_included_studies} candidate studies",
             "No eligible paired contrast"], face="#FFF8EE", edge=gold_edge)

    add_box(den_x, an_y, den_w, an_h, "Density model",
            [f"{len(density_df)} contrasts  |  {density_df['study_id'].nunique()} studies",
             "Agronomically matched baselines"], face="#EAF2FB")
    add_box(nit_x, an_y, nit_w, an_h, "Nitrogen model",
            [f"{len(nitrogen_df)} contrasts  |  {nitrogen_df['study_id'].nunique()} studies",
             "Shared-arm covariance retained"], face="#EAF2FB")

    # Vertical main-flow arrows; horizontal exclusion arrows.
    add_arrow((main_c, id_y), (main_c, sc_y + sc_h))
    add_arrow((main_c, sc_y), (main_c, inc_y + inc_h))
    add_arrow((main_x + main_w, sc_y + sc_h / 2), (ex_x, sc_y + sc_h / 2), color=gold_edge)
    add_arrow((main_x + main_w, inc_y + inc_h / 2), (ex_x, inc_y + inc_h / 2), color=gold_edge)

    # Orthogonal split: vertical trunk, horizontal bus, vertical arrowheads.
    branch_y = 0.245
    ax.plot([main_c, main_c], [inc_y, branch_y], color=slate, linewidth=1.35)
    ax.plot([den_c, nit_c], [branch_y, branch_y], color=slate, linewidth=1.35)
    add_arrow((den_c, branch_y), (den_c, an_y + an_h))
    add_arrow((nit_c, branch_y), (nit_c, an_y + an_h))

    fig.savefig(FIG_DIR / "fig1_workflow.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG_DIR / "fig1_workflow.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def make_coverage_figure(arms: pd.DataFrame) -> None:
    plot_df = arms.loc[
        arms["study_id"].isin(MAIN_IDS) & arms["arm_source"].eq("treatment")
        & arms["density"].notna() & arms["n_rate"].notna() & arms["yield_mean"].notna()
    ].copy()
    plot_df["n_rate_plot"] = plot_df["n_rate"]
    plot_df["yield_t_ha"] = plot_df["yield_mean"] / 1000.0
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    # Okabe-Ito colorblind-safe three-color palette keyed to climate macro.
    climate_palette = {
        "Arid/semi-arid": "#D55E00",
        "Subtropical/tropical": "#009E73",
        "Temperate": "#0072B2",
        "Mixed/unclear": "#999999",
    }
    sns.scatterplot(
        data=plot_df,
        x="density",
        y="n_rate_plot",
        hue="climate_macro",
        palette=climate_palette,
        size="yield_t_ha",
        sizes=(40, 200),
        alpha=0.55,
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )
    ax.set_xlabel("Plant density (plants ha$^{-1}$)")
    ax.set_ylabel("Nitrogen rate (kg N ha$^{-1}$)")
    handles, labels = ax.get_legend_handles_labels()
    # Split the legend into climate (color) and yield (size) for clarity.
    climate_end = labels.index("yield_t_ha") if "yield_t_ha" in labels else len(labels)
    legend1 = ax.legend(handles[1:climate_end], labels[1:climate_end], title="Climate",
                        frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    ax.add_artist(legend1)
    size_handles = handles[climate_end + 1:]
    size_labels = labels[climate_end + 1:]
    if size_handles:
        ax.legend(size_handles, size_labels, title="Yield (t ha$^{-1}$)",
                  frameon=False, bbox_to_anchor=(1.02, 0.40), loc="upper left")
    sns.despine()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_coverage.png", dpi=400)
    fig.savefig(FIG_DIR / "fig2_coverage.pdf")
    plt.close(fig)


def make_density_figure(
    subgroup_df: pd.DataFrame,
    model: object,
    density_df: pd.DataFrame,
    overall: dict[str, float],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
    ax = axes[0]
    plot_df = subgroup_df.sort_values("target_n_bin").reset_index(drop=True)
    # Heterogeneity per subgroup is recomputed at the study-aggregated level.
    n_palette = {"<150": "#56B4E9", "150-224": "#0072B2", "225-299": "#D55E00", ">=300": "#CC79A7", "Unreported": "#999999"}
    n_groups = list(plot_df["target_n_bin"])
    y_positions = np.arange(len(plot_df))
    x_label_offset = 0.8  # tighter offset so annotations stay within the panel
    for idx, row in plot_df.iterrows():
        color = n_palette.get(row["target_n_bin"], "#0072B2")
        xerr = np.array([[row["response_pct"] - row["response_pct_low"], row["response_pct_high"] - row["response_pct"]]]).reshape(2, 1)
        ax.errorbar(
            row["response_pct"], y_positions[idx],
            xerr=xerr,
            fmt="o", color=color, capsize=4, markersize=8, markerfacecolor=color, markeredgecolor="white", linewidth=1.4,
        )
        # Compact two-line annotation: k / I² on top, τ² below to keep width narrow.
        annotation = f"k={int(row['k'])}  I²={row['i2']:.0f}%\nτ²={row['tau2']:.3f}"
        ax.text(row["response_pct_high"] + x_label_offset, y_positions[idx], annotation,
                va="center", ha="left", fontsize=7.5, color="#333333", linespacing=1.1)
    # Overall pooled estimate row.
    overall_pct = (math.exp(overall["mu"]) - 1.0) * 100.0
    overall_low = (math.exp(overall["ci_low"]) - 1.0) * 100.0
    overall_high = (math.exp(overall["ci_high"]) - 1.0) * 100.0
    overall_pos = len(plot_df) + 0.8
    overall_xerr = np.array([[overall_pct - overall_low, overall_high - overall_pct]]).reshape(2, 1)
    ax.errorbar(
        overall_pct, overall_pos,
        xerr=overall_xerr,
        fmt="D", color="#222222", capsize=5, markersize=9, markerfacecolor="#222222", markeredgecolor="white", linewidth=1.8,
    )
    ax.text(overall_high + x_label_offset, overall_pos,
            f"Pooled\nk={overall['k']}  I²={overall['i2']:.0f}%",
            va="center", ha="left", fontsize=7.8, fontweight="bold", color="#222222", linespacing=1.15)
    ax.axvline(0, color="#7A7A7A", linestyle="--", linewidth=1)
    ax.set_yticks(list(np.arange(len(plot_df))) + [overall_pos])
    ax.set_yticklabels(list(plot_df["target_n_bin"]) + ["Overall"])
    ax.set_xlabel("Yield response to higher density (%)", fontsize=10)
    ax.set_ylabel("Within-study nitrogen context", fontsize=10)
    ax.set_ylim(-0.6, overall_pos + 0.6)
    # Reserve horizontal headroom so annotations never run into the right panel.
    ax.set_xlim(right=max(overall_high + 18, plot_df["response_pct_high"].max() + 18))
    sns.despine(ax=ax)

    ax = axes[1]
    grid = pd.DataFrame({"delta_density_10k": np.tile(np.linspace(0.5, 4.5, 120), 3), "target_n_100": np.repeat([1.5, 2.25, 3.0], 120), "multi_genotype": 1})
    preds = model.get_prediction(grid).summary_frame(alpha=0.05)
    grid["fit"] = preds["mean"]
    grid["low"] = preds["mean_ci_lower"]
    grid["high"] = preds["mean_ci_upper"]
    labels = {1.5: "150 kg N ha$^{-1}$", 2.25: "225 kg N ha$^{-1}$", 3.0: "300 kg N ha$^{-1}$"}
    n_line_colors = {1.5: "#0072B2", 2.25: "#D55E00", 3.0: "#CC79A7"}
    for value, g in grid.groupby("target_n_100"):
        ax.plot(g["delta_density_10k"], (np.exp(g["fit"]) - 1) * 100, label=labels[value], linewidth=2, color=n_line_colors[value])
        ax.fill_between(g["delta_density_10k"], (np.exp(g["low"]) - 1) * 100, (np.exp(g["high"]) - 1) * 100, alpha=0.15, color=n_line_colors[value])
    ax.axhline(0, color="#7A7A7A", linestyle="--", linewidth=1)
    ax.set_xlabel("Density increment (10$^4$ plants ha$^{-1}$)", fontsize=10)
    ax.set_ylabel("Predicted yield response (%)", fontsize=10)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    sns.despine(ax=ax)
    add_panel_captions(fig, axes, ["Forest plot by nitrogen context", "Meta-regression response surface"])
    # wspace tuned so the a-panel annotations just clear the b panel without leaving a large gap.
    fig.subplots_adjust(bottom=0.20, wspace=0.38, left=0.10, right=0.97)
    fig.savefig(FIG_DIR / "fig3_density.png", dpi=400, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_density.pdf", bbox_inches="tight")
    plt.close(fig)


def make_nitrogen_figure(
    subgroup_df: pd.DataFrame,
    model: object,
    nitrogen_df: pd.DataFrame,
    overall: dict[str, float],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
    ax = axes[0]
    plot_df = subgroup_df.sort_values("target_density_bin").reset_index(drop=True)
    d_palette = {"<60k": "#56B4E9", "60-75k": "#E69F00", "75-90k": "#D55E00", ">=90k": "#CC79A7", "Unreported": "#999999"}
    y_positions = np.arange(len(plot_df))
    x_label_offset = 1.5
    for idx, row in plot_df.iterrows():
        color = d_palette.get(row["target_density_bin"], "#E69F00")
        low_evidence = ""
        if int(row["k"]) < 4:
            low_evidence = "\n(low evidence)"
        xerr = np.array([[row["response_pct"] - row["response_pct_low"], row["response_pct_high"] - row["response_pct"]]]).reshape(2, 1)
        ax.errorbar(
            row["response_pct"], y_positions[idx],
            xerr=xerr,
            fmt="o", color=color, capsize=4, markersize=8, markerfacecolor=color, markeredgecolor="white", linewidth=1.4,
        )
        annotation = f"k={int(row['k'])}  I²={row['i2']:.0f}%\nτ²={row['tau2']:.3f}{low_evidence}"
        ax.text(row["response_pct_high"] + x_label_offset, y_positions[idx], annotation,
                va="center", ha="left", fontsize=7.5, color="#333333", linespacing=1.1)
    overall_pct = (math.exp(overall["mu"]) - 1.0) * 100.0
    overall_low = (math.exp(overall["ci_low"]) - 1.0) * 100.0
    overall_high = (math.exp(overall["ci_high"]) - 1.0) * 100.0
    overall_pos = len(plot_df) + 0.8
    overall_xerr = np.array([[overall_pct - overall_low, overall_high - overall_pct]]).reshape(2, 1)
    ax.errorbar(
        overall_pct, overall_pos,
        xerr=overall_xerr,
        fmt="D", color="#222222", capsize=5, markersize=9, markerfacecolor="#222222", markeredgecolor="white", linewidth=1.8,
    )
    ax.text(overall_high + x_label_offset, overall_pos,
            f"Pooled\nk={overall['k']}  I²={overall['i2']:.0f}%",
            va="center", ha="left", fontsize=7.8, fontweight="bold", color="#222222", linespacing=1.15)
    ax.axvline(0, color="#7A7A7A", linestyle="--", linewidth=1)
    ax.set_yticks(list(np.arange(len(plot_df))) + [overall_pos])
    ax.set_yticklabels(list(plot_df["target_density_bin"]) + ["Overall"])
    ax.set_xlabel("Yield response to higher N (%)", fontsize=10)
    ax.set_ylabel("Within-study density context", fontsize=10)
    ax.set_ylim(-0.6, overall_pos + 0.6)
    ax.set_xlim(right=max(overall_high + 25, plot_df["response_pct_high"].max() + 25))
    sns.despine(ax=ax)

    ax = axes[1]
    grid = pd.DataFrame({"delta_n_100": np.tile(np.linspace(0.5, 3.5, 120), 3), "target_density_10k": np.repeat([6.0, 7.5, 9.0], 120), "multi_genotype": 1})
    preds = model.get_prediction(grid).summary_frame(alpha=0.05)
    grid["fit"] = preds["mean"]
    grid["low"] = preds["mean_ci_lower"]
    grid["high"] = preds["mean_ci_upper"]
    labels = {6.0: "60k plants ha$^{-1}$", 7.5: "75k plants ha$^{-1}$", 9.0: "90k plants ha$^{-1}$"}
    d_line_colors = {6.0: "#E69F00", 7.5: "#D55E00", 9.0: "#CC79A7"}
    for value, g in grid.groupby("target_density_10k"):
        ax.plot(g["delta_n_100"], (np.exp(g["fit"]) - 1) * 100, label=labels[value], linewidth=2, color=d_line_colors[value])
        ax.fill_between(g["delta_n_100"], (np.exp(g["low"]) - 1) * 100, (np.exp(g["high"]) - 1) * 100, alpha=0.15, color=d_line_colors[value])
    ax.axhline(0, color="#7A7A7A", linestyle="--", linewidth=1)
    ax.set_xlabel("N increment (100 kg N ha$^{-1}$)", fontsize=10)
    ax.set_ylabel("Predicted yield response (%)", fontsize=10)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    sns.despine(ax=ax)
    add_panel_captions(fig, axes, ["Forest plot by density context", "Meta-regression response surface"])
    fig.subplots_adjust(bottom=0.20, wspace=0.38, left=0.10, right=0.97)
    fig.savefig(FIG_DIR / "fig4_nitrogen.png", dpi=400, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_nitrogen.pdf", bbox_inches="tight")
    plt.close(fig)


def make_genotype_era_figure(arms: pd.DataFrame) -> None:
    """Cultivar-era yield-density response curves from M037.

    A quadratic density response is fit per era × N stratum to remain
    consistent with the meta-regression (where the quadratic density term
    is significant). The two panels share the y-axis and the legend is
    drawn only once.
    """
    df = arms.loc[
        arms["study_id"].eq("M037")
        & arms["arm_source"].eq("treatment")
        & arms["yield_mean"].gt(0)
        & arms["density"].notna()
        & arms["n_rate"].notna()
        & arms["release_year"].notna()
    ].copy()
    df["era_group"] = np.where(df["release_year"] < 1980, "Pre-1980", "1980 and later")
    df["density_k"] = df["density"] / 1000.0
    era_palette = {"Pre-1980": "#E69F00", "1980 and later": "#0072B2"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    handles_labels: list[tuple] = []
    for ax, n_level in zip(axes, [150.0, 225.0]):
        subset = df.loc[df["n_rate"].eq(n_level)].copy()
        if subset.empty:
            continue
        ax.scatter(subset["density"], subset["yield_mean"],
                   c=subset["era_group"].map(era_palette), s=44, alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3)
        # Quadratic fits are descriptive and restricted to each era's observed
        # density range; no curve is extrapolated into an unsupported range.
        for era, era_df in subset.groupby("era_group"):
            if len(era_df) >= 3 and era_df["density"].nunique() >= 2:
                quad = np.polyfit(era_df["density"], era_df["yield_mean"], deg=2)
                x_grid = np.linspace(era_df["density"].min(), era_df["density"].max(), 200)
                y_pred = np.polyval(quad, x_grid)
                ax.plot(x_grid, y_pred, color=era_palette[era], linewidth=2.0, label=era)
            else:
                # Fall back to a single mean reference if quadratic fit is not identifiable.
                ax.axhline(era_df["yield_mean"].mean(), color=era_palette[era], linestyle=":", linewidth=1.4, label=f"{era} (mean)")
        ax.set_title(f"{int(n_level)} kg N ha$^{{-1}}$", fontsize=10.5)
        ax.set_xlabel("Plant density (plants ha$^{-1}$)")
        if ax is axes[0]:
            ax.set_ylabel("Yield (kg ha$^{-1}$)")
        sns.despine(ax=ax)
        if not handles_labels:
            handles, labels = ax.get_legend_handles_labels()
            handles_labels = list(zip(handles, labels))
    if handles_labels:
        handles, labels = zip(*handles_labels)
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    add_panel_captions(
        fig, axes,
        [
            "Yield–density response at 150 kg N ha$^{-1}$",
            "Yield–density response at 225 kg N ha$^{-1}$",
        ],
    )
    fig.subplots_adjust(bottom=0.22, wspace=0.12, top=0.88)
    fig.savefig(FIG_DIR / "fig5_genotype_era.png", dpi=400, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_genotype_era.pdf", bbox_inches="tight")
    plt.close(fig)


def make_synergy_figure(nitrogen_df: pd.DataFrame) -> None:
    """Study-aware descriptive yield and INP summaries by management cell."""
    cell_stats = summarize_synergy_cells(nitrogen_df)
    order_density = ["<60k", "60-75k", "75-90k", ">=90k"]
    order_n = ["<150", "150-224", "225-299", ">=300"]
    heat_yield = cell_stats.pivot(index="target_density_bin", columns="target_n_bin", values="yield_pct")
    heat_inp = cell_stats.pivot(index="target_density_bin", columns="target_n_bin", values="mean_inp_weighted")
    heat_n = cell_stats.pivot(index="target_density_bin", columns="target_n_bin", values="n")
    heat_k = cell_stats.pivot(index="target_density_bin", columns="target_n_bin", values="k")
    heat_yield = heat_yield.reindex(index=order_density, columns=order_n)
    heat_inp = heat_inp.reindex(index=order_density, columns=order_n)
    heat_n = heat_n.reindex(index=order_density, columns=order_n)
    heat_k = heat_k.reindex(index=order_density, columns=order_n)

    # Mask both color and annotation for sparse cells. Reporting n and k makes
    # clear that many contrasts can still arise from a small number of studies.
    eligible = heat_n.notna() & heat_n.ge(3)
    yield_plot = heat_yield.where(eligible)
    inp_plot = heat_inp.where(eligible)
    yield_annot = heat_yield.copy().astype(object)
    inp_annot = heat_inp.copy().astype(object)
    for r in heat_yield.index:
        for c in heat_yield.columns:
            if not bool(eligible.loc[r, c]):
                yield_annot.loc[r, c] = "—"
                inp_annot.loc[r, c] = "—"
            else:
                label_n = int(heat_n.loc[r, c])
                label_k = int(heat_k.loc[r, c])
                yield_annot.loc[r, c] = f"{heat_yield.loc[r, c]:.1f}\nn={label_n}, k={label_k}"
                inp_annot.loc[r, c] = f"{heat_inp.loc[r, c]:.1f}\nn={label_n}, k={label_k}"

    yield_cmap = plt.get_cmap("YlGnBu").copy()
    inp_cmap = plt.get_cmap("YlGn").copy()
    yield_cmap.set_bad("#F2F2F2")
    inp_cmap.set_bad("#F2F2F2")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    sns.heatmap(yield_plot, cmap=yield_cmap, annot=yield_annot, fmt="", linewidths=0.7,
                linecolor="white", cbar_kws={"label": "Yield response (%)"}, ax=axes[0])
    axes[0].set_xlabel("Treatment N rate (kg N ha$^{-1}$)")
    axes[0].set_ylabel("Treatment density")
    sns.heatmap(inp_plot, cmap=inp_cmap, annot=inp_annot, fmt="", linewidths=0.7,
                linecolor="white", cbar_kws={"label": "INP (kg grain kg$^{-1}$ N)"}, ax=axes[1])
    axes[1].set_xlabel("Treatment N rate (kg N ha$^{-1}$)")
    axes[1].set_ylabel("")
    add_panel_captions(
        fig, axes,
        ["Study-aware weighted yield gain", "Study-aware weighted INP"],
        y=-0.22,
    )
    fig.text(
        0.5, 0.035,
        "n = contrasts; k = studies. Cells with n < 3 are masked in both color and label.\n"
        "Within-study GLS aggregation is followed by DL random-effects synthesis across independent studies.",
        ha="center", va="bottom", fontsize=8.5, style="italic", linespacing=1.35,
    )
    fig.subplots_adjust(bottom=0.28, wspace=0.32, top=0.95)
    fig.savefig(FIG_DIR / "fig6_synergy.png", dpi=400, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_synergy.pdf", bbox_inches="tight")
    plt.close(fig)


def make_funnel_plot(
    df: pd.DataFrame,
    filename: str,
    color: str,
    xlabel: str,
    overall: dict[str, float] | None = None,
    egger: dict[str, float] | None = None,
) -> None:
    """Funnel plot with pseudo-95% CI contour, overall-effect vertical line
    and Egger regression line.

    Plots study-aggregated precision (1/SE) on the y-axis against the
    study-aggregated log response ratio on the x-axis, with shaded pseudo-CI
    contours derived from the pooled random-effects mean. The Egger regression
    is fitted to the same study-level points shown in the plot.
    """
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    indep = aggregate_independent(df)
    summary = overall if overall is not None else random_effects_summary(indep)
    mu = summary["mu"]
    se = summary["se"]
    # Precision grid.
    precision_max = float((1.0 / np.sqrt(indep["vi"])).max())
    precision_min = float((1.0 / np.sqrt(indep["vi"])).min())
    grid_se = np.linspace(max(precision_min * 0.8, 1e-3), precision_max * 1.02, 200)
    grid_precision = grid_se
    # Pseudo 95% CI at each precision: mean ± 1.96 × SE.
    ci_low_x = mu - 1.96 / grid_precision
    ci_high_x = mu + 1.96 / grid_precision
    ax.fill_betweenx(grid_precision, ci_low_x, ci_high_x, color="#9ECBE0", alpha=0.35, label="Pseudo 95% CI")
    # Overall effect vertical line.
    ax.axvline(mu, color="#444444", linestyle="--", linewidth=1.2, label="Pooled effect")
    # Scatter the same study-level effects used for the Egger regression.
    ax.scatter(indep["yi"], 1.0 / np.sqrt(indep["vi"]), color=color, alpha=0.8, s=48,
               edgecolor="white", linewidth=0.6, label="Study aggregates")
    # Egger regression line: std_effect = intercept + slope × precision,
    # which means yi/SE = a + b × (1/SE) → yi = a×SE + b → x = b + a/precision.
    if egger is not None:
        a = egger.get("intercept", 0.0)
        b = egger.get("slope", 0.0)
        egger_x = b + a / grid_precision
        ax.plot(egger_x, grid_precision, color=PALETTE["red"], linewidth=1.6, label=f"Egger regression (p={egger.get('intercept_p', float('nan')):.3f})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Precision (1 / SE)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{filename}.png", dpi=400)
    fig.savefig(FIG_DIR / f"{filename}.pdf")
    plt.close(fig)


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
    apply_style()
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

    make_workflow_figure(density_df, nitrogen_df, info, arms)
    make_coverage_figure(arms)
    make_density_figure(density_subgroup, density_model, density_df, density_overall)
    make_nitrogen_figure(nitrogen_subgroup, nitrogen_model, nitrogen_df, nitrogen_overall)
    make_genotype_era_figure(arms)
    make_synergy_figure(nitrogen_df)
    make_funnel_plot(
        density_df, "figS1_funnel_density", PALETTE["blue"],
        "Study-aggregated density lnRR", overall=density_overall, egger=egger_density_study,
    )
    make_funnel_plot(
        nitrogen_df, "figS2_funnel_nitrogen", PALETTE["orange"],
        "Study-aggregated nitrogen lnRR", overall=nitrogen_overall, egger=egger_nitrogen_study,
    )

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
