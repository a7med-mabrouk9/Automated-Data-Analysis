from io import BytesIO
import pandas as pd


MAX_EXCEL_ROWS = 1_048_575  # excluding header row
MAX_EXCEL_COLS = 16_384


def export_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def _strip_timezones(df):
    tz_cols = df.select_dtypes(include=["datetimetz"]).columns
    if len(tz_cols) == 0:
        return df

    result = df.copy()
    for col in tz_cols:
        result[col] = result[col].dt.tz_convert("UTC").dt.tz_localize(None)
    return result


def export_excel(df, sheet_name="Data"):
    if df.shape[0] > MAX_EXCEL_ROWS:
        raise ValueError(
            f"Dataset has {df.shape[0]:,} rows, exceeding Excel's limit of "
            f"{MAX_EXCEL_ROWS:,} rows. Export as CSV instead."
        )
    if df.shape[1] > MAX_EXCEL_COLS:
        raise ValueError(
            f"Dataset has {df.shape[1]:,} columns, exceeding Excel's limit of "
            f"{MAX_EXCEL_COLS:,} columns. Export as CSV instead."
        )

    export_df = _strip_timezones(df)
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name=sheet_name)

    return output.getvalue()


def export_report(df):
    report = [
        "DATA ANALYSIS REPORT",
        "=" * 40,
        f"Rows: {df.shape[0]}",
        f"Columns: {df.shape[1]}",
        f"Missing Values: {int(df.isnull().sum().sum())}",
        f"Duplicate Rows: {int(df.duplicated().sum())}",
    ]

    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        "display.width", 200,
    ):
        report.append("\nColumn Information:")
        report.append(str(df.dtypes))

        report.append("\nMissing Values per Column:")
        report.append(str(df.isnull().sum()))

        report.append("\nDescriptive Statistics:")
        if df.empty:
            report.append("(Dataset is empty)")
        else:
            report.append(str(df.describe(include="all")))

    return "\n".join(report).encode("utf-8")
