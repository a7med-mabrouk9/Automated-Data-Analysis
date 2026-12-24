import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler


def label_encode(df, columns):
    df = df.copy()
    encoders = {}

    for col in columns:
        if col not in df.columns:
            continue

        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col].astype(str))
        encoders[col] = encoder

    return df, encoders


def one_hot_encode(df, columns):
    valid_columns = [col for col in columns if col in df.columns]

    return pd.get_dummies(
        df,
        columns=valid_columns,
        dtype=int
    )


def standard_scale(df, columns):
    df = df.copy()
    scaler = StandardScaler()

    valid_columns = [
        col for col in columns
        if col in df.columns
    ]

    if valid_columns:
        df[valid_columns] = scaler.fit_transform(df[valid_columns])

    return df, scaler


def minmax_scale(df, columns):
    df = df.copy()
    scaler = MinMaxScaler()

    valid_columns = [
        col for col in columns
        if col in df.columns
    ]

    if valid_columns:
        df[valid_columns] = scaler.fit_transform(df[valid_columns])

    return df, scaler