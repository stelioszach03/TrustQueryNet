"""Every dataset wrapper must survive clone_with_transform.

The trainer calls clone_with_transform to build an eval view of the training
split. BaseImageDataset implements it as self.__class__(manifest=..., transform=...),
which silently breaks any subclass that takes extra constructor arguments —
CIFAR100Dataset needs base_dataset, so `run_experiment.py --config
configs/quick_cifar100.yaml` crashed with

    TypeError: CIFAR100Dataset.__init__() missing 1 required positional
    argument: 'base_dataset'

only after the 169 MB CIFAR-100 download had finished.
"""

from __future__ import annotations

import inspect

import pandas as pd
from PIL import Image

from trustquerynet.data.cifar100 import CIFAR100Dataset
from trustquerynet.data.common import BaseImageDataset
from trustquerynet.data.ham10000_isic import HAM10000Dataset
from trustquerynet.data.isic2019 import ISIC2019Dataset


class _StubCIFAR:
    def __getitem__(self, index: int):
        return Image.new("RGB", (4, 4)), 0


def _manifest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "group_id": ["a", "b"],
            "data_idx": [0, 1],
            "y_clean": [0, 1],
            "split": ["train", "train"],
        }
    )


def test_cifar100_clone_with_transform_preserves_base_dataset():
    base = _StubCIFAR()
    dataset = CIFAR100Dataset(manifest=_manifest(), base_dataset=base)

    clone = dataset.clone_with_transform(transform=None)

    assert isinstance(clone, CIFAR100Dataset)
    assert clone.base_dataset is base
    assert len(clone) == len(dataset)
    assert clone[0]["y_clean"] == 0


def test_every_dataset_subclass_can_be_cloned_from_its_own_signature():
    """A subclass with extra required __init__ args must override clone_with_transform."""

    for cls in (CIFAR100Dataset, HAM10000Dataset, ISIC2019Dataset):
        params = inspect.signature(cls.__init__).parameters
        extra_required = [
            name
            for name, p in params.items()
            if name not in {"self", "manifest", "transform"}
            and p.default is inspect.Parameter.empty
            and p.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        if extra_required:
            assert (
                cls.clone_with_transform is not BaseImageDataset.clone_with_transform
            ), (
                f"{cls.__name__} requires {extra_required} but inherits "
                "BaseImageDataset.clone_with_transform, which cannot supply them"
            )
