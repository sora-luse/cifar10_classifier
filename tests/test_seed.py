import torch

from cifar10_classifier.seed import set_seed


def test_set_seed_reproducibility() -> None:
    set_seed(123)
    a = torch.randn(2, 3)
    set_seed(123)
    b = torch.randn(2, 3)
    assert torch.equal(a, b)
