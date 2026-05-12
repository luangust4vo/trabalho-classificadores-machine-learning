from pathlib import Path
import pandas as pd
import json


def load_data(filename):
    df = pd.read_csv(filename, header=None)
    df.columns = [
        "top-left",
        "top-mid",
        "top-right",
        "mid-left",
        "mid-mid",
        "mid-right",
        "bot-left",
        "bot-mid",
        "bot-right",
        "class",
    ]

    return df, len(df)


def remove_invalid_rows(df):
    invalid_mask = (
        df.astype(str).apply(lambda col: col.str.strip()).isin({"?", "-1"}).any(axis=1)
    )
    new_df = df[~invalid_mask]
    return new_df.reset_index(drop=True), len(new_df)


def encode_from_config(df):
    config_dir = Path("core")
    config_path = config_dir / "config.json"

    if not config_path.exists():
        print(f"Aviso: {config_path} não encontrado. Pulando encoding por config.")
        return df

    with open(config_path, "r") as f:
        config = json.load(f)
        cols_to_encode = config.get("cols-to-encode", {})

        for col, json_file in cols_to_encode.items():
            json_path = config_dir / json_file
            if not json_path.exists():
                print(f"Aviso: {json_path} não encontrado. Pulando coluna {col}.")
                continue

            with open(json_path, "r", encoding="utf-8") as f:
                mapping = json.load(f)

                if all(isinstance(v, int) for v in mapping.values()):
                    df[col] = df[col].map(mapping).astype(int)
                else:
                    sorted_ranges = sorted(mapping.items(), key=lambda x: x[1])
                    edges = [v for _, v in sorted_ranges]
                    bins = sorted(set([min(edges)] + edges))
                    labels = list(range(len(bins) - 1))

                    df[col] = pd.cut(
                        df[col],
                        bins=bins,
                        labels=labels,
                        include_lowest=True,
                        right=True,
                        duplicates="drop",
                    ).astype(int)

    return df


def encode_categorical_columns(df):
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            unq = df[col].unique()
            mapping = {k: v for v, k in enumerate(unq)}
            df[col] = df[col].map(mapping)
    return df


def shuffle_and_split(df, train_ratio=0.8, random_state=42):
    df_shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    ntr = int(len(df_shuffled) * train_ratio)

    train_df = df_shuffled.iloc[:ntr].reset_index(drop=True)
    test_df = df_shuffled.iloc[ntr:].reset_index(drop=True)

    return train_df, test_df


def process_dataset(filename):
    df, original_length = load_data(filename)
    df, new_length = remove_invalid_rows(df)
    df = encode_from_config(df)
    df = encode_categorical_columns(df)

    return df, original_length, new_length
