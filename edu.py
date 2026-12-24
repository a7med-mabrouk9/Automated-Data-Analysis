import pandas as pd


def descriptive_statistics(df):
    return df.describe(include="all")


def numerical_statistics(df):
    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        return pd.DataFrame()

    result = pd.DataFrame({
        "Mean": numerical_df.mean(),
        "Median": numerical_df.median(),
        "Mode": numerical_df.mode().iloc[0],
        "Standard Deviation": numerical_df.std(),
        "Minimum": numerical_df.min(),
        "Maximum": numerical_df.max()
    })

    return result


def frequency_distribution(df, column):
    if column not in df.columns:
        raise ValueError("Column not found")

    return df[column].value_counts(dropna=False)


def group_by_analysis(df, group_column, target_column, operation="mean"):
    if group_column not in df.columns or target_column not in df.columns:
        raise ValueError("Column not found")

    if operation not in ["mean", "sum", "count", "min", "max", "median"]:
        raise ValueError("Invalid aggregation operation")

    return df.groupby(
        group_column,
        dropna=False
    )[target_column].agg(operation).reset_index()


def correlation_matrix(df):
    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        return pd.DataFrame()

    return numerical_df.corr()


def analyze_relationship(df, column1, column2):
    if column1 not in df.columns or column2 not in df.columns:
        raise ValueError("Column not found")

    if (
        pd.api.types.is_numeric_dtype(df[column1])
        and pd.api.types.is_numeric_dtype(df[column2])
    ):
        return df[[column1, column2]].corr()

    return pd.crosstab(
        df[column1],
        df[column2],
        dropna=False
    )