import pytest
import torch

from digits_mlops.model import DigitMLP


@pytest.mark.unit
def test_network_dimensions_and_gradients():
    network = DigitMLP(channels=8)
    predictions = network(torch.rand(3, 1, 8, 8))
    assert predictions.shape == (3, 10)
    predictions.mean().backward()
    assert network.features[0].weight.grad is not None


@pytest.mark.unit
def test_network_rejects_bad_input():
    with pytest.raises(ValueError):
        DigitMLP()(torch.zeros(2, 64))
    with pytest.raises(ValueError):
        DigitMLP(channels=0)
