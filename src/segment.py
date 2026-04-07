from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def load_data(path: str = "data/customers.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def train_kmeans(df: pd.DataFrame, n_clusters: int = 3, random_state: int = 42) -> pd.DataFrame:
    features = df[["age", "annual_income_k", "spending_score"]]
    scaled = StandardScaler().fit_transform(features)

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(scaled)

    result = df.copy()
    result["segment"] = labels
    return result


def export_segments(df: pd.DataFrame, out_path: str = "data/segmented_customers.csv") -> Path:
    out = Path(out_path)
    df.to_csv(out, index=False)
    return out


def main() -> None:
    df = load_data()
    segmented = train_kmeans(df, n_clusters=3)
    out = export_segments(segmented)
    print(f"Segmented data exported to: {out}")
    print(segmented["segment"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
