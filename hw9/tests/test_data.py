import numpy as np
import pytest

from digits_mlops.data import load_dataset, prepare_dataset, save_dataset


@pytest.mark.unit
def test_split_is_reproducible_and_normalized():
    first = prepare_dataset(seed=17)
    second = prepare_dataset(seed=17)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert first["x_train"].shape[1:] == (8, 8)
    assert len(first["x_train"]) + len(first["x_test"]) == 1797
    assert first["x_train"].min() >= 0
    assert first["x_train"].max() <= 1
    assert set(first["y_train"]) == set(range(10))


@pytest.mark.unit
def test_invalid_test_size():
    with pytest.raises(ValueError):
        prepare_dataset(test_size=1)


@pytest.mark.integration
def test_save_and_load(tmp_path):
    path = tmp_path / "digits.npz"
    save_dataset(path)
    arrays = load_dataset(path)
    assert arrays["x_test"].ndim == 3
    assert arrays["y_train"].dtype == np.int64
