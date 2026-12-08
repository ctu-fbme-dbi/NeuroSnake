#!/usr/bin/env python3
"""Streamlit browser for NeuroSnake overlap metric CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


REQUIRED_COLUMNS = {
    "subject",
    "hemisphere",
    "object_type",
    "label",
    "mask_name",
    "engine_a",
    "method_a",
    "engine_b",
    "method_b",
    "metric",
    "value",
    "unit",
    "metric_version",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--csv", default="results/parcellation_overlap.csv")
    args, _ = parser.parse_known_args()
    return args


@st.cache_data(show_spinner=False)
def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "unit" not in df:
        df["unit"] = "legacy_unspecified"
    if "metric_version" not in df:
        df["metric_version"] = "legacy_unversioned"
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")
    df = df.copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    df["method_a_full"] = df["engine_a"].astype(str) + ":" + df["method_a"].astype(str)
    df["method_b_full"] = df["engine_b"].astype(str) + ":" + df["method_b"].astype(str)
    df["method_pair"] = df["method_a_full"] + " vs " + df["method_b_full"]
    return df


def _select_filter(df: pd.DataFrame, column: str, label: str) -> tuple[pd.DataFrame, str]:
    values = sorted(v for v in df[column].dropna().astype(str).unique())
    selected = st.sidebar.selectbox(label, ["All", *values])
    if selected == "All":
        return df, selected
    return df[df[column].astype(str) == selected], selected


def _select_contract_filter(
    df: pd.DataFrame, column: str, label: str
) -> tuple[pd.DataFrame, str]:
    values = sorted(v for v in df[column].dropna().astype(str).unique())
    if not values:
        raise ValueError(f"No values are available for required contract field {column}.")
    selected = st.sidebar.selectbox(label, values)
    return df[df[column].astype(str) == selected], selected


def _render_heatmap(df: pd.DataFrame) -> None:
    st.subheader("Pairwise Mean")
    if df.empty:
        st.info("No rows match the current filters.")
        return

    matrix = pd.pivot_table(
        df,
        index="method_a_full",
        columns="method_b_full",
        values="value",
        aggfunc="mean",
    )
    if matrix.empty:
        st.info("No pairwise matrix can be built from the current filters.")
        return

    width = max(6, 0.8 * len(matrix.columns))
    height = max(4, 0.45 * len(matrix.index))
    fig, ax = plt.subplots(figsize=(width, height))
    sns.heatmap(matrix, annot=True, fmt=".3g", cmap="viridis", ax=ax)
    ax.set_xlabel("Engine B:method B")
    ax.set_ylabel("Engine A:method A")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _render_distribution(df: pd.DataFrame) -> None:
    st.subheader("Distribution")
    if df.empty:
        st.info("No rows match the current filters.")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    if df["method_pair"].nunique() > 1:
        sns.boxplot(data=df, x="method_pair", y="value", ax=ax)
        ax.tick_params(axis="x", rotation=45)
        for tick in ax.get_xticklabels():
            tick.set_horizontalalignment("right")
    else:
        sns.histplot(data=df, x="value", bins=20, kde=True, ax=ax)
    ax.set_xlabel("Method pair" if df["method_pair"].nunique() > 1 else "Value")
    ax.set_ylabel("Value")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    csv_path = Path(args.csv)

    st.set_page_config(page_title="NeuroSnake Overlap Metrics", layout="wide")
    st.title("NeuroSnake Overlap Metrics")
    st.caption(str(csv_path))

    if not csv_path.is_file():
        st.error(f"CSV not found: {csv_path}")
        st.stop()

    try:
        df = _load_csv(str(csv_path))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load CSV: {exc}")
        st.stop()

    st.sidebar.header("Filters")
    filtered, _ = _select_filter(df, "object_type", "Object type")
    filtered, _ = _select_filter(filtered, "metric", "Metric")
    filtered, _ = _select_contract_filter(filtered, "unit", "Metric unit")
    filtered, _ = _select_contract_filter(
        filtered, "metric_version", "Metric version"
    )
    filtered, _ = _select_filter(filtered, "hemisphere", "Hemisphere")
    filtered, _ = _select_filter(filtered, "label", "Label")

    heatmap_df = filtered.copy()
    filtered, _ = _select_filter(filtered, "method_pair", "Method pair")

    st.metric("Rows", len(filtered))
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        _render_heatmap(heatmap_df)
    with right:
        _render_distribution(filtered)


if __name__ == "__main__":
    main()
