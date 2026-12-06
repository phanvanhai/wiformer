# BiMamba (KUSTTHY) on UT-HAR with the original code

Goal: check whether the ~99 % reported for BiMamba on UT-HAR comes from its evaluation protocol.

- `orig/`: the original repo files, unchanged (github.com/KUSTTHY/WiFi-Signal-based-Human-Activity-Recognition-using-Bidirectional-Mamba-State-Space-Models, Apache-2.0, see `orig/LICENSE`).
- `vim_mamba.py`: the Vim "v1" bidirectional Mamba mixer (`bimamba_type="v1"`, which the original model uses and which exists only in the Vim fork of mamba_ssm), re-implemented on the standard mamba_ssm as Vim's `bimamba_inner_ref`.
- `run_ut.py`: `run.py --dataset UT`, with the original data loading, split, loaders, model and train / test functions. The only changes are non-numerical; they are listed in its docstring.
- `kaggle_bimamba_check.txt`: Kaggle notebook (2 cells).

Original protocol: per-file min-max, `reshape(N, 90, 250)`, val = test = X_val + X_test (996 samples), batch 128 with drop_last, Adam 1e-3, 100 epochs, no scheduler, no class weights, no checkpoint (the last-epoch model is tested, but the accuracy on val+test is printed every epoch).

`summary.json` contains the following fields:

- `acc_last_epoch`: accuracy of the last-epoch model, as the original code computes it (mean of the per-batch accuracies).
- `acc_max`: the best of the per-epoch accuracies (what you would get by picking the best epoch on the test data).
- `acc_exact_last`: sample-level accuracy of the last-epoch model.

Difference from the `baselines` branch BiMamba (models/bidirectional_mamba.py): that port drops `bimamba_type="v1"`, so its mixers scan in one direction only (bidirectionality comes only from the layer pairs), and it has 8 x 180 x 16 = 23,040 fewer parameters on UT-HAR (no `A_b_log`).
