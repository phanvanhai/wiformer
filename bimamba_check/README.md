# BiMamba on UT-HAR: our model, the original evaluation protocol

Goal: check whether the ~99 % reported for BiMamba on UT-HAR comes from its evaluation protocol. The model is kept as in all our baseline results (`models/bimamba.py`); only the protocol is the original one.

- `orig/`: the original repo files, unchanged (github.com/KUSTTHY/WiFi-Signal-based-Human-Activity-Recognition-using-Bidirectional-Mamba-State-Space-Models, Apache-2.0, see `orig/LICENSE`). `dataset.py` and `train_and_test.py` are used as they are; `run.py` and `bidirectional_mamba.py` are kept for reference only.
- `run_ut.py`: `run.py --dataset UT` with our BiMamba in place of the original model. The other changes are non-numerical; they are listed in its docstring.
- `kaggle_bimamba_check.txt`: Kaggle notebook (2 cells).

Original protocol: per-file min-max, `reshape(N, 90, 250)`, val = test = X_val + X_test (996 samples), batch 128 with drop_last, Adam 1e-3, 100 epochs, no scheduler, no class weights, no checkpoint (the last-epoch model is tested, but the accuracy on val+test is printed every epoch).

`summary.json` contains the following fields:

- `acc_last_epoch`: accuracy of the last-epoch model, as the original code computes it (mean of the per-batch accuracies).
- `acc_max`: the best of the per-epoch accuracies (what you would get by picking the best epoch on the test data).
- `acc_exact_last`: sample-level accuracy of the last-epoch model.

Note: the original model creates its Mamba blocks with `bimamba_type="v1"` (Vim fork of mamba_ssm: each mixer also scans backwards, extra `A_b_log`). `models/bidirectional_mamba.py` drops it, which gives 23,040 fewer parameters on UT-HAR.
