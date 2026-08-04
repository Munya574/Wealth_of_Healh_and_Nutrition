import pandas as pd

from src.split import create_shared_split


def test_create_shared_split_accepts_csv_string_booleans(tmp_path):
    df = pd.DataFrame(
        {
            "uid": [f"p{i}" for i in range(20)],
            "metabolic_syndrome": [0, 1] * 10,
            "diet_recall_reliable": ["True"] * 18 + ["False", None],
        }
    )
    train, test = create_shared_split(df, tmp_path, test_size=1 / 3)

    assert len(train) + len(test) == 18
    assert set(train["uid"]).isdisjoint(test["uid"])
