"""
Build the final "Incremental Media Impact Analysis" report from the raw MMM
contribution file.  Add-on for the Report Generation step.

    raw CSV  (<month>_model_contribution_overall_vN.csv)
        +  previous report used as TEMPLATE (.xlsm with the pivot tabs)
        ->  new report (.xlsm)

What the report is, and what this code does
-------------------------------------------
The report is a set of pivot-table tabs (Enterprise View, Media Contribution
Total, Channel Contribution, plus hidden helper tabs) that read from two data tabs:

    contribution_overall_rev_multi_   all weeks, all channels   (Excel table "Table1")
    YTD                               Jan..<current month> of this year and last year

This code does the data half of the refresh that is otherwise done by hand:
  1. reads + validates the raw CSV
  2. converts it to the layout of the data tab (real Excel dates, column order,
     date-sorted) and builds the YTD subset
  3. drops both into a copy of the template, resizes the table / filters
  4. repoints the pivot caches at the new data and flags them
     refreshOnLoad, so Excel rebuilds every pivot when the file is opened

What it does NOT do (Excel-only work, see the notes in the module docstring of
`build_report`):  pivots cannot be recalculated from Python, so the numbers in the
pivot tabs are only current after the file has been opened in Excel once.

Usage (stand-alone):
    python incremental_report.py --config report.yml
Usage (from the existing report step):
    from incremental_report import build_report
    build_report(cfg["incremental_report"])
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from copy import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from openpyxl import load_workbook
from openpyxl.pivot.cache import WorksheetSource
from openpyxl.utils import get_column_letter

logger = logging.getLogger("incremental_report")

# Column order of the data tabs in the report (must match the template)
DATA_COLS = [
    "date", "Property_Type", "incremental_rev", "channel", "year", "cost_usd",
    "month", "quarter", "Yr_Qtr", "Yr_Mth", "media_channel_ind",
]
REQUIRED_RAW = ["date", "Property_Type", "incremental_rev", "channel", "cost_usd", "media_channel_ind"]
PERIOD_COLS = ["year", "month", "quarter", "Yr_Qtr", "Yr_Mth"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# =============================================================================
# Small I/O helpers
# =============================================================================
def _localize(path: str, tmp_dir: str) -> str:
    """openpyxl needs a local file; fetch from S3 when given an s3:// URI."""
    if not str(path).startswith("s3://"):
        return str(path)
    import boto3

    bucket, _, key = str(path)[5:].partition("/")
    local = os.path.join(tmp_dir, os.path.basename(key))
    boto3.client("s3").download_file(bucket, key, local)
    return local


def _upload(local: str, s3_uri: str) -> None:
    import boto3

    bucket, _, key = s3_uri[5:].partition("/")
    boto3.client("s3").upload_file(local, bucket, key)


# =============================================================================
# 1. Read + validate the raw file
# =============================================================================
def load_raw(csv_path: str, date_format: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_RAW if c not in df.columns]
    if missing:
        raise ValueError(f"Raw file is missing required columns: {missing}")

    parsed = pd.to_datetime(df["date"], format=date_format, errors="coerce")
    if parsed.isna().any():
        bad = df.loc[parsed.isna(), "date"].unique()[:5]
        raise ValueError(f"{int(parsed.isna().sum())} dates do not match '{date_format}', e.g. {list(bad)}")
    df["date"] = parsed
    return df


def derive_period_labels(df: pd.DataFrame) -> pd.DataFrame:
    """year / month / quarter / Yr_Qtr / Yr_Mth from the week-start date.
    This is the convention the raw file itself follows."""
    out = df.copy()
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month.map(lambda m: MONTHS[m - 1])
    out["quarter"] = out["date"].dt.quarter
    out["Yr_Qtr"] = out["year"].astype(str) + "Q" + out["quarter"].astype(str)
    out["Yr_Mth"] = out["year"].astype(str) + out["month"]
    return out


def apply_period_overrides(df: pd.DataFrame, overrides: list[dict]) -> pd.DataFrame:
    """Re-assign a week to a different reporting month, e.g. a week that starts on
    30 Aug but is reported in September.  Quarter / Yr_Qtr / Yr_Mth are rebuilt."""
    out = df.copy()
    for o in overrides or []:
        wk, month = pd.Timestamp(o["week_start"]), o["month"]
        if month not in MONTHS:
            raise ValueError(f"period_overrides: '{month}' is not one of {MONTHS}")
        m = out["date"] == wk
        if not m.any():
            logger.warning("period_override for %s matched no rows", wk.date())
            continue
        mnum = MONTHS.index(month) + 1
        out.loc[m, "month"] = month
        out.loc[m, "quarter"] = (mnum - 1) // 3 + 1
        out.loc[m, "Yr_Qtr"] = out.loc[m, "year"].astype(str) + "Q" + out.loc[m, "quarter"].astype(str)
        out.loc[m, "Yr_Mth"] = out.loc[m, "year"].astype(str) + month
        logger.info("Override: week %s reported as %s (%d rows)", wk.date(), month, int(m.sum()))
    return out


def validate(df: pd.DataFrame, template_channels: set[str] | None, cfg: dict) -> dict[str, Any]:
    """Raises on errors that would corrupt the report; returns a dict of warnings."""
    warns: list[str] = []
    key = ["date", "Property_Type", "channel"]

    # --- errors ---------------------------------------------------------------
    dup = df.duplicated(key).sum()
    if dup:
        raise ValueError(f"{dup} duplicate rows on {key} - the pivots would double count.")
    if df["incremental_rev"].isna().any():
        raise ValueError(f"{int(df['incremental_rev'].isna().sum())} rows have empty incremental_rev.")
    if not np.isfinite(df["incremental_rev"]).all():
        raise ValueError("incremental_rev contains inf values.")

    # --- warnings -------------------------------------------------------------
    n_dates, n_types, n_ch = df["date"].nunique(), df["Property_Type"].nunique(), df["channel"].nunique()
    if len(df) != n_dates * n_types * n_ch:
        warns.append(f"Not a complete grid: {len(df)} rows vs {n_dates} weeks x {n_types} property types x "
                     f"{n_ch} channels = {n_dates * n_types * n_ch}.")

    gaps = df.drop_duplicates("date")["date"].sort_values().diff().dropna().dt.days
    if (gaps != 7).any():
        warns.append(f"{int((gaps != 7).sum())} week gaps are not 7 days.")

    expected = set(cfg.get("expected_property_types", ["Comparable", "Non_Comparable"]))
    odd = set(df["Property_Type"].unique()) - expected
    if odd:
        warns.append(f"Unexpected Property_Type values (pivot filters will not show them): {sorted(odd)}")

    # media channels whose spend dropped to zero in the latest weeks while they still carry revenue
    n = int(cfg.get("zero_spend_check_weeks", 4))
    last = sorted(df["date"].unique())[-n:]
    media = df[df["media_channel_ind"] == 1]
    recent = media[media["date"].isin(last)].groupby("channel")["cost_usd"].sum(min_count=1).fillna(0)
    earlier = media[~media["date"].isin(last)].groupby("channel")["cost_usd"].sum(min_count=1).fillna(0)
    zero = sorted(c for c in recent.index if recent[c] == 0 and earlier.get(c, 0) > 0)
    if zero:
        warns.append(f"Media channels with ZERO spend in the last {n} weeks but spend earlier "
                     f"(spend may not be loaded yet): {zero}")

    if template_channels is not None:
        new, gone = set(df["channel"]) - template_channels, template_channels - set(df["channel"])
        if new:
            warns.append(f"Channels not in the template: {sorted(new)} - pivot layouts / formulas need a manual check.")
        if gone:
            warns.append(f"Channels in the template but not in the new data: {sorted(gone)}")

    # period labels vs the week-start convention
    chk = derive_period_labels(df[["date"]].drop_duplicates())
    lab = df.drop_duplicates("date").set_index("date")[["Yr_Mth", "Yr_Qtr"]]
    cmp = chk.set_index("date")[["Yr_Mth", "Yr_Qtr"]].join(lab, rsuffix="_given")
    bad = cmp[(cmp["Yr_Mth"] != cmp["Yr_Mth_given"]) | (cmp["Yr_Qtr"] != cmp["Yr_Qtr_given"])]
    if len(bad):
        ex = ", ".join(f"{d.date()}->{r.Yr_Mth_given}" for d, r in bad.head(3).iterrows())
        warns.append(f"{len(bad)} week(s) carry period labels that differ from the week-start date ({ex}).")

    for w in warns:
        logger.warning(w)
    return {"warnings": warns, "rows": int(len(df)), "weeks": int(n_dates), "channels": int(n_ch)}


# =============================================================================
# 2. Shape the two data tabs
# =============================================================================
def build_data_tab(df: pd.DataFrame) -> pd.DataFrame:
    out = df[DATA_COLS].copy()
    # stable sort so the within-week order of the raw file is kept
    return out.sort_values("date", kind="stable").reset_index(drop=True)


def build_ytd_tab(data: pd.DataFrame, ytd_cfg: dict) -> pd.DataFrame:
    """Same columns, restricted to Jan..<end month> of the latest year and the year before.
    Defaults: end month = month label of the latest week, years = latest and latest-1."""
    latest = data.loc[data["date"].idxmax()]
    end_month = ytd_cfg.get("end_month") or latest["month"]
    end_num = MONTHS.index(end_month) + 1
    years = ytd_cfg.get("years") or [int(latest["year"]) - 1, int(latest["year"])]
    mnum = data["month"].map(lambda m: MONTHS.index(m) + 1)
    ytd = data[data["year"].isin(years) & (mnum <= end_num)].copy()
    logger.info("YTD tab: years %s, Jan-%s, %d rows, %d weeks", years, end_month, len(ytd), ytd["date"].nunique())
    return ytd.reset_index(drop=True)


# =============================================================================
# 3. Write into the template
# =============================================================================
def _py(v):
    """pandas/numpy scalar -> plain python value openpyxl can write (NaN -> empty cell)."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
        return None
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return None if np.isnan(v) else float(v)
    return v


def replace_sheet_data(ws, data: pd.DataFrame) -> int:
    """Overwrite A2:K<n> with `data`, keeping the template's cell formats; return last row."""
    header = [c.value for c in ws[1][: len(DATA_COLS)]]
    if header != DATA_COLS:
        raise ValueError(f"Sheet '{ws.title}' header {header} does not match expected {DATA_COLS}")

    styles = [copy(ws.cell(row=2, column=j + 1)._style) for j in range(len(DATA_COLS))]
    old_last = ws.max_row
    new_last = len(data) + 1

    for i, row in enumerate(data[DATA_COLS].itertuples(index=False, name=None), start=2):
        for j, v in enumerate(row, start=1):
            c = ws.cell(row=i, column=j, value=_py(v))
            c._style = copy(styles[j - 1])

    if old_last > new_last:
        ws.delete_rows(new_last + 1, old_last - new_last)
    return new_last


def resize_table_and_filter(ws, last_row: int, table_name: str | None) -> None:
    ref = f"A1:{get_column_letter(len(DATA_COLS))}{last_row}"
    if table_name and table_name in ws.tables:
        t = ws.tables[table_name]
        t.ref = ref
        if t.autoFilter is not None:
            t.autoFilter.ref = ref
        if getattr(t, "sortState", None) is not None:
            t.sortState.ref = f"A2:{get_column_letter(len(DATA_COLS))}{last_row}"
            for cond in t.sortState.sortCondition:
                cond.ref = f"A1:A{last_row}"
    if ws.auto_filter and ws.auto_filter.ref:
        ws.auto_filter.ref = ref


def repoint_pivot_caches(wb, sheet_last_row: dict[str, int], broken_name_to_sheet: dict[str, str]) -> list[str]:
    """Point every pivot cache that reads a data tab at the new extent and mark it
    refreshOnLoad.  Caches fed by other tabs (e.g. ADR) are left alone."""
    table_names = {n for ws in wb for n in ws.tables}
    seen, notes = set(), []
    for ws in wb:
        for p in ws._pivots:
            cache = p.cache
            if id(cache) in seen:
                continue
            seen.add(id(cache))
            src = cache.cacheSource.worksheetSource
            if src is None:
                continue

            if src.name:  # named-range / table source
                if src.name in table_names:
                    cache.refreshOnLoad = True
                    notes.append(f"{ws.title}: cache on table '{src.name}' -> refreshOnLoad")
                elif src.name in broken_name_to_sheet:
                    target = broken_name_to_sheet[src.name]
                    cache.cacheSource.worksheetSource = WorksheetSource(
                        sheet=target, ref=f"A1:{get_column_letter(len(DATA_COLS))}{sheet_last_row[target]}")
                    cache.refreshOnLoad = True
                    notes.append(f"cache on missing name '{src.name}' repointed to sheet '{target}'")
                else:
                    notes.append(f"WARNING cache source '{src.name}' not found in workbook and not mapped")
            elif src.sheet in sheet_last_row:  # fixed-range source on a data tab
                src.ref = f"A1:{get_column_letter(len(DATA_COLS))}{sheet_last_row[src.sheet]}"
                cache.refreshOnLoad = True
                notes.append(f"cache on '{src.sheet}' range -> {src.ref}, refreshOnLoad")
    for n in notes:
        logger.info(n)
    return notes


# =============================================================================
# 4. Orchestration
# =============================================================================
def build_report(cfg: dict) -> dict[str, Any]:
    """
    cfg keys (see report_generation_incremental_report.yml):
      raw_csv_path, template_path, output_path, date_format,
      data_sheet, ytd_sheet, data_table_name, ytd {enabled,end_month,years},
      period_overrides [...], rebuild_period_labels, fail_on_warnings,
      broken_cache_names {Table2: YTD}, s3_output_uri

    After this runs, open the output once in Excel (it refreshes the pivots on open)
    and save, before circulating it.  Month / quarter selections inside the pivot
    filters (e.g. which months the Enterprise View compares) are set in Excel.
    """
    data_sheet = cfg.get("data_sheet", "contribution_overall_rev_multi_")
    ytd_sheet = cfg.get("ytd_sheet", "YTD")
    table_name = cfg.get("data_table_name", "Table1")
    ytd_cfg = cfg.get("ytd", {"enabled": True})

    with tempfile.TemporaryDirectory() as tmp:
        template = _localize(cfg["template_path"], tmp)
        raw_path = _localize(cfg["raw_csv_path"], tmp)

        # ---- raw -> data tab layout ------------------------------------------
        df = load_raw(raw_path, cfg.get("date_format", "%d-%m-%Y"))
        have_labels = all(c in df.columns for c in PERIOD_COLS)
        if not have_labels or cfg.get("rebuild_period_labels", False):
            df = derive_period_labels(df)
        df = apply_period_overrides(df, cfg.get("period_overrides", []))

        wb = load_workbook(template, keep_vba=True)  # keep_vba keeps the .xlsm package type
        if data_sheet not in wb.sheetnames:
            raise ValueError(f"Template has no sheet '{data_sheet}'. Sheets: {wb.sheetnames}")

        tpl_channels = {
            r[0] for r in wb[data_sheet].iter_rows(min_row=2, min_col=4, max_col=4, values_only=True) if r[0]
        } or None
        report = validate(df, tpl_channels, cfg)
        if report["warnings"] and cfg.get("fail_on_warnings", False):
            raise RuntimeError("Validation warnings treated as errors: " + " | ".join(report["warnings"]))

        data = build_data_tab(df)
        last_rows = {data_sheet: replace_sheet_data(wb[data_sheet], data)}
        resize_table_and_filter(wb[data_sheet], last_rows[data_sheet], table_name)

        if ytd_cfg.get("enabled", True):
            if ytd_sheet not in wb.sheetnames:
                raise ValueError(f"Template has no sheet '{ytd_sheet}'")
            ytd = build_ytd_tab(data, ytd_cfg)
            last_rows[ytd_sheet] = replace_sheet_data(wb[ytd_sheet], ytd)
            resize_table_and_filter(wb[ytd_sheet], last_rows[ytd_sheet], None)
            report["ytd_rows"] = int(len(ytd))

        notes = repoint_pivot_caches(wb, last_rows, cfg.get("broken_cache_names", {"Table2": ytd_sheet}))

        out = Path(cfg["output_path"])
        if not str(out).startswith("s3://"):
            out.parent.mkdir(parents=True, exist_ok=True)
            local_out = str(out)
        else:
            local_out = os.path.join(tmp, os.path.basename(str(out)))
        wb.save(local_out)

        report.update({
            "output": str(out), "data_rows": int(len(data)),
            "week_range": [str(data["date"].min().date()), str(data["date"].max().date())],
            "pivot_cache_notes": notes,
        })
        if str(out).startswith("s3://"):
            _upload(local_out, str(out))
        if cfg.get("s3_output_uri"):
            _upload(local_out, cfg["s3_output_uri"])

    if not str(cfg["output_path"]).startswith("s3://"):
        Path(str(cfg["output_path"]) + ".build_log.json").write_text(json.dumps(report, indent=2, default=str))
    logger.info("Report written: %s", cfg["output_path"])
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the incremental media impact report")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg = cfg.get("incremental_report", cfg)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    build_report(cfg)


if __name__ == "__main__":
    main()
