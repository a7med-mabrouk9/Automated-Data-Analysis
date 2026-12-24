import pandas as pd
from io import BytesIO


def export_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def export_excel(df):
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cleaned Data")

    return output.getvalue()


def export_report(df):
    report = []

    report.append("DATA ANALYSIS REPORT")
    report.append("=" * 40)
    report.append(f"Rows: {df.shape[0]}")
    report.append(f"Columns: {df.shape[1]}")
    report.append("\nColumn Information:")
    report.append(str(df.dtypes))
    report.append("\nDescriptive Statistics:")
    report.append(str(df.describe(include="all")))

    return "\n".join(report).encode("utf-8")