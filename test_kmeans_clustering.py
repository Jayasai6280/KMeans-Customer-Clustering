import pytest
import pandas as pd

from kmeans_clustering import load_data, perform_clustering


def test_dataset_loads():
    data = load_data()
    assert not data.empty


def test_required_columns_exist():
    data = load_data()
    assert "Annual_Income" in data.columns
    assert "Spending_Score" in data.columns
    assert "Purchase_Frequency" in data.columns


def test_dataset_has_30_customers():
    data = load_data()
    assert len(data) == 30


def test_clustering_runs_successfully():
    data = load_data()
    clustered_data, scores, best_k = perform_clustering(data)

    assert "Cluster" in clustered_data.columns
    assert 2 <= best_k <= 6
    assert len(scores) == 5


def test_silhouette_scores_are_valid():
    data = load_data()
    _, scores, _ = perform_clustering(data)

    for score in scores.values():
        assert -1 <= score <= 1


def test_missing_file_error(tmp_path):
    import os

    original_directory = os.getcwd()

    try:
        os.chdir(tmp_path)

        with pytest.raises(FileNotFoundError):
            load_data()
    finally:
        os.chdir(original_directory)