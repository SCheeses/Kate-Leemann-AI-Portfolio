"""Data loading and quality checks (midterm cleaning steps, packaged and reusable)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CATEGORY_NAMES = {
    "business": "Business",
    "entertainment": "Entertainment",
    "politics": "Politics",
    "sport": "Sports",
    "tech": "Technology",
}


@dataclass
class ValidationReport:
    original_rows: int = 0
    missing_removed: int = 0
    empty_removed: int = 0
    duplicates_removed: int = 0
    conflicting_labels: int = 0
    retained_rows: int = 0
    category_counts: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Original rows: {self.original_rows}",
                 f"Removed (missing / empty / duplicate): {self.missing_removed} / "
                 f"{self.empty_removed} / {self.duplicates_removed}",
                 f"Retained rows: {self.retained_rows}",
                 f"Categories: {self.category_counts}"]
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


class DataValidator:
    """Standardize the BBC CSV (or any text/label CSV) and report data quality."""

    def __init__(self, text_col: str = "Text", label_col: str = "Category", id_col: str = "ArticleId",
                 min_words: int = 20):
        self.text_col, self.label_col, self.id_col = text_col, label_col, id_col
        self.min_words = min_words

    def load(self, path: str | Path) -> pd.DataFrame:
        """Read a CSV and check the required columns exist."""
        df = pd.read_csv(path)
        missing = {self.text_col, self.label_col} - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        return df

    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
        """Standardize columns, drop missing/empty/conflicting/duplicate rows, map category names."""
        report = ValidationReport(original_rows=len(df))
        out = df.rename(columns={self.id_col: "article_id", self.text_col: "content",
                                 self.label_col: "category"}).copy()
        if "article_id" not in out:
            out["article_id"] = range(1, len(out) + 1)

        before = len(out)
        out = out.dropna(subset=["content", "category"])
        report.missing_removed = before - len(out)

        out["content"] = out["content"].astype(str).str.strip()
        out["category"] = out["category"].astype(str).str.strip().str.lower()
        before = len(out)
        out = out[out["content"].ne("") & out["category"].ne("")]
        report.empty_removed = before - len(out)

        conflicts = out.groupby("content")["category"].nunique()
        report.conflicting_labels = int((conflicts > 1).sum())
        if report.conflicting_labels:
            report.warnings.append(f"{report.conflicting_labels} identical texts have conflicting labels; "
                                   "all copies were dropped.")
            out = out[~out["content"].isin(conflicts[conflicts > 1].index)]

        before = len(out)
        out = out.drop_duplicates(subset="content").reset_index(drop=True)
        report.duplicates_removed = before - len(out)

        out["category"] = out["category"].replace(CATEGORY_NAMES)
        out["category"] = out["category"].where(out["category"].str[0].str.isupper(),
                                                out["category"].str.title())
        out["word_count"] = out["content"].str.split().str.len()
        short = int((out["word_count"] < self.min_words).sum())
        if short:
            report.warnings.append(f"{short} articles have fewer than {self.min_words} words.")
        report.retained_rows = len(out)
        report.category_counts = out["category"].value_counts().to_dict()
        smallest, largest = min(report.category_counts.values()), max(report.category_counts.values())
        if largest > 2 * smallest:
            report.warnings.append("Class imbalance above 2:1; prefer macro F1 over accuracy.")
        return out, report

    def load_and_clean(self, path):
        """``load`` followed by ``clean``."""
        return self.clean(self.load(path))


def validate_article_text(text, min_chars: int = 10) -> str:
    """Validate one incoming article; raise ``ValueError`` with a helpful message."""
    if not isinstance(text, str):
        raise ValueError("Article text must be a string.")
    text = text.strip()
    if len(text) < min_chars:
        raise ValueError(f"Please provide at least {min_chars} characters of article text.")
    return text
