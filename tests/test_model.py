import pytest
import torch

from cifar10_classifier.model import SimpleCNN


@pytest.mark.parametrize("batch_size", [1, 4, 8])
def test_simple_cnn_output_shape(batch_size: int) -> None:
    model = SimpleCNN(num_classes=10)
    dummy_input = torch.randn(batch_size, 3, 32, 32)
    output = model(dummy_input)
    assert output.shape == (batch_size, 10)
