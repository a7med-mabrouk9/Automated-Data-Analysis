import plotly.express as px
import plotly.figure_factory as ff


def create_histogram(df, column):
    return px.histogram(df, x=column, title=f"Histogram of {column}")


def create_bar_chart(df, column):
    counts = df[column].value_counts().reset_index()
    counts.columns = [column, "Count"]
    return px.bar(counts, x=column, y="Count", title=f"Bar Chart of {column}")


def create_pie_chart(df, column):
    counts = df[column].value_counts().reset_index()
    counts.columns = [column, "Count"]
    return px.pie(counts, names=column, values="Count", title=f"Pie Chart of {column}")


def create_box_plot(df, column):
    return px.box(df, y=column, title=f"Box Plot of {column}")


def create_scatter_plot(df, x_column, y_column):
    return px.scatter(df, x=x_column, y=y_column, title=f"{x_column} vs {y_column}")


def create_line_chart(df, x_column, y_column):
    return px.line(df, x=x_column, y=y_column, title=f"{y_column} over {x_column}")


def create_correlation_heatmap(df):
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        raise ValueError("No numerical columns available")

    correlation = numeric_df.corr()

    fig = px.imshow(
        correlation,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        title="Correlation Heatmap"
    )
    return fig