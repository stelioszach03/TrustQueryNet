import numpy as np
import pytest
import torch

from trustquerynet.uncertainty.mc_dropout import predict_mc_dropout
from trustquerynet.models.backbones import create_backbone


class ReorderedLoader:
    def __init__(self):
        self.iteration = 0

    def __iter__(self):
        order = [0, 1] if self.iteration == 0 else [1, 0]
        self.iteration += 1
        yield {
            "image": torch.tensor([[8., 0.], [0., 8.]])[order],
            "y_clean": torch.tensor([0, 1])[order],
            "index": torch.tensor([10, 20])[order],
        }


class StableDropoutFixture(torch.nn.Module):
    """Exercises dropout on zero activations to isolate index alignment."""
    def __init__(self):
        super().__init__()
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, x):
        return x + self.dropout(torch.zeros_like(x))


def test_samples_remain_aligned_when_loader_order_changes():
    result = predict_mc_dropout(StableDropoutFixture(), ReorderedLoader(), torch.device("cpu"), 2)
    np.testing.assert_array_equal(result["indices"], [10, 20])
    np.testing.assert_allclose(result["samples"][0], result["samples"][1])
    np.testing.assert_array_equal(result["mean_probs"].argmax(axis=1), [0, 1])


def test_original_module_modes_are_restored_on_failure():
    model = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(2, 2))
    model.train()
    model[1].eval()
    before = [m.training for m in model.modules()]
    with pytest.raises(KeyError):
        predict_mc_dropout(model, [{}], torch.device("cpu"), 2)
    assert [m.training for m in model.modules()] == before


@pytest.mark.parametrize("samples", [0, -1])
def test_nonpositive_sample_count_is_rejected(samples):
    with pytest.raises(ValueError, match="positive"):
        predict_mc_dropout(torch.nn.Identity(), ReorderedLoader(), torch.device("cpu"), samples)


def test_mc_path_without_active_dropout_fails_closed():
    with pytest.raises(ValueError, match="dropout"):
        predict_mc_dropout(torch.nn.Identity(), ReorderedLoader(), torch.device("cpu"), 2)
    with pytest.raises(ValueError, match="dropout"):
        predict_mc_dropout(torch.nn.Sequential(torch.nn.Dropout(0), torch.nn.Identity()), ReorderedLoader(), torch.device("cpu"), 2)


def test_explicit_head_dropout_is_available_on_configured_timm_backbone():
    torch.set_num_threads(2)
    model = create_backbone("efficientnet_b0", False, 2, 32, mc_dropout_head_rate=0.2)
    head = model.get_classifier()
    assert isinstance(head, torch.nn.Sequential)
    assert isinstance(head[0], torch.nn.Dropout) and head[0].p == 0.2


def test_mc_samples_are_stochastic_repeatable_and_do_not_update_batchnorm():
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout(0.5), torch.nn.Linear(2, 2, bias=False))
    with torch.no_grad():
        model[2].weight.copy_(torch.tensor([[1., -1.], [-1., 1.]]))
    model.train()
    model[0].eval()
    modes = [module.training for module in model.modules()]
    state = {key: value.clone() for key, value in model.state_dict().items()}
    loader = [{"image": torch.tensor([[1., 2.], [3., 4.]]), "y_clean": torch.tensor([0, 1]), "index": torch.tensor([0, 1])}]
    torch.manual_seed(17)
    first = predict_mc_dropout(model, loader, torch.device("cpu"), 4)
    torch.manual_seed(17)
    second = predict_mc_dropout(model, loader, torch.device("cpu"), 4)
    np.testing.assert_array_equal(first["samples"], second["samples"])
    assert not np.array_equal(first["samples"][0], first["samples"][1])
    assert [module.training for module in model.modules()] == modes
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    assert first["mechanism"]["dropout_forward_calls"] == 4
    assert first["mechanism"]["identical_probability_passes"] is False


def test_unused_dropout_module_cannot_fake_mc_capability():
    class Unused(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = torch.nn.Dropout(0.5)

        def forward(self, x):
            return x

    model = Unused()
    with pytest.raises(ValueError, match="not exercised"):
        predict_mc_dropout(model, ReorderedLoader(), torch.device("cpu"), 2)
    assert not model.dropout._forward_hooks


@pytest.mark.parametrize("samples", [1, True, 2.5])
def test_mc_uncertainty_requires_at_least_two_integer_samples(samples):
    with pytest.raises(ValueError, match="at least 2"):
        predict_mc_dropout(StableDropoutFixture(), ReorderedLoader(), torch.device("cpu"), samples)
