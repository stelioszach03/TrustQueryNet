# Explicit MC-dropout capability and calibration

The earlier quick `efficientnet_b0` configuration requested MC dropout but created no nonzero registered dropout modules. Repeated inference therefore reused a deterministic predictor. Sample-index alignment alone did not fix that mechanism.

Current code rejects MC/BALD execution when no supported registered dropout module has probability strictly between0 and1. It also checks that such modules are actually exercised, requires at least two integer-valued draws, records module probabilities/call counts and identifies identical probability passes. Module modes and temporary hooks are restored on success or failure; batch-normalization statistics stay frozen during MC inference.

For a newly trained classifier, explicitly configure:

```yaml
training:
  mc_dropout_head_rate: 0.2
uncertainty:
  method: mc_dropout
  mc_dropout_samples: 8
```

This inserts a registered dropout module immediately before the backbone's exposed classifier. It is **head dropout**, not stochastic sampling of every backbone layer. The default rate remains0 for deterministic configurations. Checkpoints trained with the additional head module must be reconstructed with the same architecture/configuration; older checkpoints are not silently treated as compatible. The current quick-CIFAR template writes to a new `quick-cifar100-active-mc-head-v2` output directory.

The MC mean prediction and calibrated prediction now use the same predictive distribution. Validation MC means are converted to log probabilities, a scalar temperature is fitted using validation labels only, and it is applied to test MC means. Deterministic mode continues to use its logits. Sample IDs/labels are checked during alignment. This is empirical temperature scaling, not proof of calibrated clinical failure probabilities.

The archived main HAM configurations use softmax confidence; an unused `mc_dropout_samples` field does not make those results MC-dropout experiments. Their numbers and source artifacts are unchanged. The new mechanism is covered by synthetic CPU tests, including a tiny one-epoch trainer integration, but these tests are not medical accuracy evidence. See the separately frozen real-data pilot protocol/results when available.

```sh
PYTHONPATH=. python -m pytest tests/test_mc_dropout.py tests/test_mc_training_integration.py tests/test_training.py -q
```

Tests cover absent/unused dropout, explicit timm head construction, stochastic repeatability with reset seeds, untouched model/batchnorm state, sample alignment, strict draw counts and matching calibration inputs. Positive dropout execution does not itself establish that its uncertainty ranking is useful; measured held-out comparisons are still required.
