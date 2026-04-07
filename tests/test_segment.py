from src.segment import load_data, train_kmeans


def test_load_data_has_rows() -> None:
    df = load_data("data/customers.csv")
    assert len(df) > 0
    assert {"age", "annual_income_k", "spending_score"}.issubset(df.columns)


def test_train_kmeans_adds_segment_column() -> None:
    df = load_data("data/customers.csv")
    result = train_kmeans(df, n_clusters=3)
    assert "segment" in result.columns
    assert result["segment"].nunique() == 3
