#!/usr/bin/env python3
"""
CSV Data Cleaner for Machine Learning & Data Manipulation
Cleans CSV files and provides a web interface to view changes.
"""
import pandas as pd
import numpy as np
import json
import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import warnings
warnings.filterwarnings('ignore')

import re

_PLAIN_NUMBER_RE = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$')


def _is_plain_number(s: str) -> bool:
    return bool(_PLAIN_NUMBER_RE.match(str(s).strip()))

class CSVCleaner:
    def __init__(self, df: pd.DataFrame):
        self.original = df.copy()
        self.df = df.copy()
        self.report = {
            "original_shape": list(df.shape),
            "steps": [],
            "column_changes": {},
            "final_shape": None
        }

    def clean(self) -> pd.DataFrame:
        """Run all cleaning steps."""
        self._remove_empty_rows_cols()
        self._fix_column_names()
        self._handle_missing_values()
        self._convert_types()
        self._remove_duplicates()
        self._handle_outliers()
        self._scale_numerical()  # before encoding so 0/1 dummies are not scaled
        self._encode_categorical()
        self.report["final_shape"] = list(self.df.shape)
        return self.df

    def _remove_empty_rows_cols(self):
        """Remove completely empty rows and columns."""
        before = self.df.shape
        self.df = self.df.dropna(axis=0, how='all').dropna(axis=1, how='all')
        self._log_step("remove_empty", before, self.df.shape, "Removed completely empty rows/columns")

    def _fix_column_names(self):
        """Clean column names: lowercase, no spaces, no special chars."""
        old_cols = list(self.df.columns)
        new_cols = [c.strip().lower().replace(' ', '_').replace('-', '_') for c in old_cols]
        new_cols = [''.join(c for c in x if c.isalnum() or c == '_').strip('_') or 'col' for x in new_cols]
        # Handle duplicates
        seen = {}
        for i, col in enumerate(new_cols):
            if col in seen:
                seen[col] += 1
                new_cols[i] = f"{col}_{seen[col]}"
            else:
                seen[col] = 0
        self.df.columns = new_cols
        self.report["column_changes"]["renamed"] = dict(zip(old_cols, new_cols))

    def _handle_missing_values(self):
        """Smart missing value handling per column type."""
        for col in self.df.columns:
            missing_pct = self.df[col].isna().mean()
            if missing_pct == 0:
                continue
            if missing_pct > 0.5:
                self.df = self.df.drop(columns=[col])
                self._log_step(f"drop_high_missing_{col}",
                    (len(self.df), len(self.df.columns)+1), self.df.shape,
                    f"Dropped column {col} ({missing_pct:.1%} missing)")
            elif self.df[col].dtype in ['object', 'string']:
                mode_val = self.df[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else "unknown"
                self.df[col] = self.df[col].fillna(fill_val)
                self._log_step(f"fill_categorical_{col}", None, None,
                    f"Filled {col} missing with mode: {fill_val}")
            else:
                median_val = self.df[col].median()
                self.df[col] = self.df[col].fillna(median_val)
                self._log_step(f"fill_numerical_{col}", None, None,
                    f"Filled {col} missing with median: {median_val:.4f}")

    def _convert_types(self):
        """Convert columns to appropriate types."""
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                # Try datetime — but never on bare numbers: pandas parses '1001'
                # as the year 1001, which would corrupt ID-like columns.
                sample = self.df[col].dropna().astype(str).str.strip()
                looks_numeric = sample.map(lambda s: _is_plain_number(s)).mean() if len(sample) else 0
                if looks_numeric < 0.5:
                    try:
                        converted = pd.to_datetime(self.df[col], errors='raise')
                        if converted.notna().mean() > 0.8:
                            self.df[col] = converted
                            self._log_step(f"to_datetime_{col}", None, None,
                                f"Converted {col} to datetime")
                            continue
                    except:
                        pass
                # Try numeric
                try:
                    converted = pd.to_numeric(self.df[col], errors='raise')
                    if converted.notna().mean() > 0.8:
                        self.df[col] = converted
                        self._log_step(f"to_numeric_{col}", None, None,
                            f"Converted {col} to numeric")
                except:
                    pass

    def _remove_duplicates(self):
        """Remove duplicate rows."""
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        removed = before - len(self.df)
        if removed > 0:
            self._log_step("remove_duplicates", (before, len(self.df.columns)), self.df.shape,
                f"Removed {removed} duplicate rows")

    def _handle_outliers(self):
        """Cap outliers using IQR method for numerical columns."""
        for col in self.df.select_dtypes(include=[np.number]).columns:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = ((self.df[col] < lower) | (self.df[col] > upper)).sum()
            if outliers > 0:
                self.df[col] = self.df[col].clip(lower, upper)
                self._log_step(f"cap_outliers_{col}", None, None,
                    f"Capped {outliers} outliers in {col} to [{lower:.4f}, {upper:.4f}]")

    def _encode_categorical(self):
        """One-hot encode categorical columns (low cardinality).

        Cardinality guard: never explode near-unique columns (IDs, emails,
        names) into sparse dummy columns — skip when most values are unique
        (unique ratio > 50%) or the category count exceeds 15.
        """
        cat_cols = self.df.select_dtypes(include=['object', 'string', 'category']).columns
        for col in cat_cols:
            unique_count = self.df[col].nunique()
            n = len(self.df)
            unique_ratio = unique_count / n if n else 0
            if 1 < unique_count <= 15 and unique_ratio <= 0.5:
                dummies = pd.get_dummies(self.df[col], prefix=col, dtype=int)
                self.df = pd.concat([self.df.drop(columns=[col]), dummies], axis=1)
                self._log_step(f"onehot_{col}", None, None,
                    f"One-hot encoded {col} ({unique_count} categories)")
            elif unique_count > 1:
                self._log_step(f"keep_text_{col}", None, None,
                    f"Kept {col} as text ({unique_count} distinct values — too many, or too unique, to one-hot encode)")

    def _scale_numerical(self):
        """Standardize numerical columns (z-score)."""
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if self.df[col].std() > 0:
                self.df[col] = (self.df[col] - self.df[col].mean()) / self.df[col].std()
                self._log_step(f"scale_{col}", None, None,
                    f"Standardized {col} (mean=0, std=1)")

    def _log_step(self, name: str, before: tuple, after: tuple, desc: str):
        self.report["steps"].append({
            "step": name,
            "before_shape": list(before) if before else None,
            "after_shape": list(after) if after else None,
            "description": desc
        })

    def get_report(self) -> Dict:
        return self.report

    def get_comparison(self, n_rows: int = 10) -> Dict:
        """Get side-by-side comparison of original vs cleaned."""
        orig_sample = self.original.head(n_rows).to_dict(orient='records')
        clean_sample = self.df.head(n_rows).to_dict(orient='records')
        return {
            "original_columns": list(self.original.columns),
            "cleaned_columns": list(self.df.columns),
            "original_sample": orig_sample,
            "cleaned_sample": clean_sample,
            "original_dtypes": {k: str(v) for k, v in self.original.dtypes.to_dict().items()},
            "cleaned_dtypes": {k: str(v) for k, v in self.df.dtypes.to_dict().items()}
        }

def _locate_header(rows) -> int:
    """Index of the real header row.

    Legacy exports often open with comment lines (# ...), blank lines, and
    metadata (e.g. 'Generated on: ...') before the table starts. Pick the first
    row within the first 20 lines whose column count equals the file's most
    common column count and which has no empty cells. Rows above it are
    preamble; a verbatim repeat of it further down (some exports repeat the
    header mid-file) is dropped as stray by _drop_header_repeats().
    """
    widths = [len(r) for r in rows if len(r) > 1]
    if not widths:
        return 0
    mode_width = max(set(widths), key=widths.count)
    for i, r in enumerate(rows[:20]):
        if len(r) != mode_width:
            continue
        if str(r[0]).strip().startswith('#'):
            continue
        if any(str(v).strip() == '' for v in r):
            continue
        return i
    return 0


def _drop_header_repeats(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that verbatim repeat the header (legacy mid-file repeats)."""
    header = [str(c).strip() for c in df.columns]
    mask = df.apply(lambda row: [str(v).strip() for v in row] == header, axis=1)
    return df[~mask]


_FOOTER_LABELS = {"total", "subtotal", "grand total", "sum"}


def _drop_footer_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop summary-footer rows ('TOTAL', 'SUBTOTAL', ...) — structural
    garbage from legacy exports, not data. Matches the first column only."""
    if df.empty:
        return df
    first = df.iloc[:, 0].astype(str).str.strip().str.lower().str.strip(':')
    return df[~first.isin(_FOOTER_LABELS)]


_NULL_TOKENS = {"", "na", "n/a", "null", "nan", "none", "nil", "-", "--"}


def _normalize_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Restore the semantics the old inferred read provided.

    The read now uses dtype=str + keep_default_na=False (so header detection
    is exact and '1001' can't become a year). Here every cell is stripped;
    null-token spellings ('', 'N/A', 'NULL', '?', ...) and blank become NaN,
    then each column is converted to numeric where it parses, so the
    downstream steps (empty-drop, fills, scaling, encoding) work as before.
    """
    out = []
    for i in range(df.shape[1]):  # positional: duplicate header names are possible
        s = df.iloc[:, i].astype(str).str.strip()
        s = s.where(~s.str.lower().isin(_NULL_TOKENS), np.nan)
        num = pd.to_numeric(s, errors='coerce')
        pos = s.notna()
        # .values forces a plain numpy array, sidestepping dtype-locked iloc assignment
        out.append(num.values if (pos.any() and num[pos].notna().mean() >= 0.8) else s.values)
    return pd.DataFrame({i: out[i] for i in range(len(out))}, index=df.index).set_axis(df.columns, axis=1)


def clean_csv(input_path: str, output_path: str = None) -> Dict:
    """Main entry point: clean a CSV file."""
    with open(input_path, newline='', encoding='utf-8-sig') as f:
        import csv as _csv
        raw_rows = list(_csv.reader(f))
    header_idx = _locate_header(raw_rows)
    # Build from the already-parsed rows: the csv module tolerates ragged
    # rows (unquoted commas, short lines) that pandas' strict parser rejects.
    # Pad short rows, fold over-long rows back into the last column.
    width = len(raw_rows[header_idx])
    body = []
    for r in raw_rows[header_idx + 1:]:
        if len(r) < width:
            r = r + [""] * (width - len(r))
        elif len(r) > width:
            r = r[:width - 1] + [",".join(r[width - 1:])]
        body.append(r)
    df = pd.DataFrame(body, columns=[str(c) for c in raw_rows[header_idx]])
    df = _drop_header_repeats(df)
    before_footer = len(df)
    df = _drop_footer_rows(df)
    footers_dropped = before_footer - len(df)
    df = _normalize_cells(df)
    skipped = f"Skipped {header_idx} preamble row(s) (comments/metadata) above the header." if header_idx else None
    cleaner = CSVCleaner(df)
    if skipped:
        cleaner._log_step("skip_preamble", None, None, skipped)
    if footers_dropped:
        cleaner._log_step("drop_footer_rows", None, None,
                          f"Dropped {footers_dropped} summary footer row(s) (TOTAL/SUBTOTAL).")
    cleaned = cleaner.clean()

    if output_path:
        cleaned.to_csv(output_path, index=False)

    return {
        "report": cleaner.get_report(),
        "comparison": cleaner.get_comparison(),
        "cleaned_data": cleaned.to_dict(orient='records'),
        "cleaned_columns": list(cleaned.columns)
    }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python cleaner.py <input.csv> [output.csv]")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None

    result = clean_csv(input_file, output_file)
    print(json.dumps(result, indent=2, default=str))