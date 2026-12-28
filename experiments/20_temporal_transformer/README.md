# 20 · Temporal Transformer tuning

All models use the same 29,450 five-minute STFT inputs. Tokens span the full frequency axis and one to three time frames. Local attention looks one token to either side in each layer; global attention can look across the window.

The search uses five fixed configurations. Each round assigns three folds to fitting, the next numbered fold to validation and one fold to testing. Validation AP selects the configuration and epoch (3 or 6). Local attention uses the global configuration and selects its epoch on the same validation fold.

## Findings

On 29,450 shared test minutes, AP/AUROC were **0.8892/0.9179** for the CNN, **0.8832/0.9156** for global attention, and **0.8909/0.9183** for local attention. The paired AP difference was -0.0060 versus the CNN (95% interval: -0.0388 to 0.0189) and -0.0077 versus local attention (-0.0232 to 0.0041). The search did not demonstrate an advantage for unrestricted attention on this dataset.

[Validation trials](validation_trials.csv) · [Selections](selected.csv) · [Held-out scores](summary.csv) · [Paired differences](paired_difference.csv)

Run `python src/temporal_transformer.py` with CUDA and the baseline cache. For Dublin checkpoints, folds 1–4 fit the model and fold 5 selects the checkpoint.
