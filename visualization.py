import plotly.express as px


def _pick_unique_label(existing_values, base_label):
    label = base_label
    suffix = 1
    while label in existing_values:
        label = f"{base_label} ({suffix})"
        suffix += 1
    return label


def _ensure_has_values(series, column_name):
    if series.dropna().empty:
        raise ValueError(f"Column '{column_name}' contains only missing values.")


def _value_counts_frame(df, column, top_n=20, include_missing=False, group_other=False):
    series = df[column]
    if include_missing:
        existing = set(series.dropna().astype(str).unique())
        missing_label = _pick_unique_label(existing, "(Missing)")
        series = series.astype("object").where(series.notna(), missing_label)

    counts = series.value_counts(dropna=not include_missing)
    if counts.empty:
        raise ValueError(
            f"Column '{column}' has no non-missing values to plot. "
            "Enable 'Include missing values' or choose another column."
        )

    if top_n and len(counts) > top_n:
        top_counts = counts.iloc[:top_n]
        if group_other:
            other_total = counts.iloc[top_n:].sum()
            counts = top_counts.copy()
            other_label = _pick_unique_label(set(counts.index.astype(str)), "Other")
            counts.loc[other_label] = other_total
        else:
            counts = top_counts

    label_col = "__category__"
    count_col = "__count__"
    frame = counts.reset_index()
    frame.columns = [label_col, count_col]
    frame[label_col] = frame[label_col].astype(str)
    return frame, label_col, count_col


def create_histogram(df, column, nbins=None):
    _ensure_has_values(df[column], column)
    kwargs = {"x": column, "title": f"Histogram of {column}"}
    if nbins:
        kwargs["nbins"] = int(nbins)
    return px.histogram(df, **kwargs)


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
    _ensure_has_values(df[column], column)
    return px.box(df, y=column, title=f"Box Plot of {column}")


def create_scatter_plot(df, x_column, y_column):
    _ensure_has_values(df[x_column], x_column)
    _ensure_has_values(df[y_column], y_column)
    valid = df[[x_column, y_column]].dropna()
    if valid.empty:
        raise ValueError(
            f"No rows have valid values for both '{x_column}' and '{y_column}'."
        )
    return px.scatter(
        valid,
        x=x_column,
        y=y_column,
        title=f"{x_column} vs {y_column}",
    )


def create_line_chart(df, x_column, y_column, aggregation="mean"):
    if x_column == y_column:
        plot_df = df[[x_column]].dropna().copy()
        plot_df["__y__"] = plot_df[x_column]
        y_plot_col = "__y__"
    else:
        plot_df = df[[x_column, y_column]].dropna().copy()
        y_plot_col = y_column

    if plot_df.empty:
        raise ValueError(
            f"No valid rows available to plot '{y_column}' over '{x_column}'."
        )

    title = f"{y_column} over {x_column}"
    if aggregation in ("mean", "sum", "median") and plot_df[x_column].duplicated().any():
        plot_df = (
            plot_df.groupby(x_column, as_index=False, dropna=False, sort=False)[y_plot_col]
            .agg(aggregation)
        )
        title = f"{aggregation.title()} of {y_column} over {x_column}"

    try:
        plot_df = plot_df.sort_values(by=x_column, kind="mergesort")
    except TypeError:
        plot_df = plot_df.sort_values(
            by=x_column,
            key=lambda s: s.astype(str),
            kind="mergesort",
        )

    return px.line(
        plot_df,
        x=x_column,
        y=y_plot_col,
        labels={y_plot_col: y_column},
        title=title,
    )


def get_correlation_columns(df):
    """Return numeric columns suitable for correlation plus any dropped column names."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    usable = []
    dropped = []
    for col in numeric_cols:
        if df[col].nunique(dropna=True) <= 1:
            dropped.append(col)
        else:
            usable.append(col)
    return usable, dropped


def create_correlation_heatmap(df):
    usable_cols, _ = get_correlation_columns(df)
    if len(usable_cols) < 2:
        raise ValueError(
            "At least two varying numerical columns are required for a correlation heatmap."
        )

    correlation = df[usable_cols].corr()
    show_values = len(usable_cols) <= 15

    return px.imshow(
        correlation,
        text_auto=".2f" if show_values else False,
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        title="Correlation Heatmap",
    )
