import pandas as pd


MAX_CROSSTAB_CELLS = 10_000


def _is_true_numeric(series):
    return (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
    )


def descriptive_statistics(df):
    if df.empty:
        return pd.DataFrame()
    return df.describe(include="all")


def numerical_statistics(df):
    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        return pd.DataFrame()

    modes = []
    for col in numerical_df.columns:
        col_modes = numerical_df[col].mode(dropna=True)
        modes.append(col_modes.iloc[0] if not col_modes.empty else pd.NA)

    return pd.DataFrame({
        "Mean": numerical_df.mean(),
        "Median": numerical_df.median(),
        "Mode": pd.Series(modes, index=numerical_df.columns),
        "Standard Deviation": numerical_df.std(),
        "Minimum": numerical_df.min(),
        "Maximum": numerical_df.max(),
    })


def frequency_distribution(df, column):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")

    return df[column].value_counts(dropna=False)


def group_by_analysis(df, group_column, target_column, operation="mean"):
    if group_column not in df.columns or target_column not in df.columns:
        raise ValueError("Selected column not found.")

    valid_ops = ("mean", "sum", "count", "min", "max", "median")
    if operation not in valid_ops:
        raise ValueError(f"Invalid aggregation operation: {operation}")

    if operation in ("mean", "median", "sum") and not _is_true_numeric(df[target_column]):
        raise ValueError(
            f"Operation '{operation}' requires a numerical target column, "
            f"but '{target_column}' has type '{df[target_column].dtype}'."
        )

    return (
        df.groupby(group_column, dropna=False)[target_column]
        .agg(operation)
        .reset_index()
    )


def correlation_matrix(df):
    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        return pd.DataFrame()

    return numerical_df.corr()


def analyze_relationship(df, column1, column2):
    if column1 not in df.columns or column2 not in df.columns:
        raise ValueError("Selected column not found.")

    if _is_true_numeric(df[column1]) and _is_true_numeric(df[column2]):
        return df[[column1, column2]].corr()

    n1 = df[column1].nunique(dropna=False)
    n2 = df[column2].nunique(dropna=False)
    if n1 * n2 > MAX_CROSSTAB_CELLS:
        raise ValueError(
            f"Crosstab between '{column1}' ({n1} unique values) and "
            f"'{column2}' ({n2} unique values) is too large ({n1 * n2:,} cells). "
            "Choose lower-cardinality columns."
        )

    return pd.crosstab(df[column1], df[column2], dropna=False)
