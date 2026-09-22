import numpy as np
import pytest
import torch

from trustquerynet.uncertainty.mc_dropout import predict_mc_dropout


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


def test_samples_remain_aligned_when_loader_order_changes():
    result = predict_mc_dropout(torch.nn.Identity(), ReorderedLoader(), torch.device("cpu"), 2)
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
