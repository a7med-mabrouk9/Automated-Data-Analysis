import plotly.express as px


def _value_counts_frame(df, column, top_n=20, include_missing=False, group_other=False):
    series = df[column]
    if include_missing:
        series = series.astype("object").where(series.notna(), "(Missing)")

    counts = series.value_counts(dropna=not include_missing)

    if top_n and len(counts) > top_n:
        top_counts = counts.iloc[:top_n]
        if group_other:
            other_total = counts.iloc[top_n:].sum()
            counts = top_counts.copy()
            other_label = "Other"
            while other_label in counts.index:
                other_label = f"{other_label} (grouped)"
            counts.loc[other_label] = other_total
        else:
            counts = top_counts

    label_col = "__category__"
    count_col = "__count__"
    frame = counts.reset_index()
    frame.columns = [label_col, count_col]
    frame[label_col] = frame[label_col].astype(str)
    return frame, label_col, count_col


def create_histogram(df, column):
    return px.histogram(df, x=column, title=f"Histogram of {column}")


def create_bar_chart(df, column, top_n=20, include_missing=False):
    counts, label_col, count_col = _value_counts_frame(
        df,
        column,
        top_n=top_n,
        include_missing=include_missing,
        group_other=False,
    )
    total_unique = df[column].nunique(dropna=not include_missing)
    title = f"Bar Chart of {column}"
    if top_n and total_unique > top_n:
        title += f" (Top {top_n} of {total_unique})"
    return px.bar(
        counts,
        x=label_col,
        y=count_col,
        labels={label_col: column, count_col: "Count"},
        title=title,
    )


def create_pie_chart(df, column, top_n=15, include_missing=False):
    counts, label_col, count_col = _value_counts_frame(
        df,
        column,
        top_n=top_n,
        include_missing=include_missing,
        group_other=True,
    )
    return px.pie(
        counts,
        names=label_col,
        values=count_col,
        title=f"Pie Chart of {column}",
    )


def create_box_plot(df, column):
    return px.box(df, y=column, title=f"Box Plot of {column}")


def create_scatter_plot(df, x_column, y_column):
    return px.scatter(
        df,
        x=x_column,
        y=y_column,
        title=f"{x_column} vs {y_column}",
    )


def create_line_chart(df, x_column, y_column):
    sorted_df = df.sort_values(by=x_column, kind="mergesort")
    return px.line(
        sorted_df,
        x=x_column,
        y=y_column,
        title=f"{y_column} over {x_column}",
    )


def create_correlation_heatmap(df):
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        raise ValueError("No numerical columns available.")

    correlation = numeric_df.corr()

    return px.imshow(
        correlation,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        title="Correlation Heatmap",
    )
