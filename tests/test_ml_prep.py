
import duckdb
import numpy as np
import pandas as pd
import pytest


from src.data_pipeline import run_sql
from src.feature_engineering import scale_frames


@pytest.mark.parametrize("method", ["StandardScaler (Z-score)", "MinMaxScaler (0-1)"])
def test_scaler_learns_from_training_rows_only(method):
    train = pd.DataFrame({"a": [0, 5, 10], "y": [1, 0, 1]}, index=[7, 3, 5])
    test = pd.DataFrame({"a": [1000], "y": [0]})
    s_train, none, s_test = scale_frames(train, ["a"], method, [train, None, test])
    ref = (train.a - train.a.mean()) / train.a.std(ddof=0) if method.startswith("Standard") else train.a / 10
    np.testing.assert_allclose(s_train.a, ref)
    assert none is None and s_test.a[0] > 10  # not squeezed into the training range
    assert list(s_train.y) == [1, 0, 1] and list(train.a) == [0, 5, 10]  # target and input untouched


def test_sql_sees_the_dataset():
    assert run_sql(pd.DataFrame({"a": [1, 2]}), "SELECT sum(a) AS s FROM df_clean").s[0] == 3


@pytest.mark.parametrize("query", ["SELECT * FROM read_text('{f}')", "COPY df_clean TO '{f}'",
                                   "SET enable_external_access = true"])
def test_sql_cannot_reach_files(tmp_path, query):
    f = tmp_path / "secret.txt"
    f.write_text("secret")
    with pytest.raises(duckdb.Error):
        run_sql(pd.DataFrame({"a": [1]}), query.format(f=f.as_posix()))
    assert f.read_text() == "secret"


def test_continuous_target_is_refused_with_advice():
    from src.machine_learning import train_and_eval_classifier
    d = pd.DataFrame({"x": range(300), "pay": range(1000, 1300)})
    with pytest.raises(ValueError, match="regression"):
        train_and_eval_classifier(d[["x"]], d.pay)
