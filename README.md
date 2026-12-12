# WiFormer: WiFi CSI human activity recognition with multiple receivers

Code for WiFormer (model `wiformer_v6`) and the baselines ResNet1D, CNN-GRU, THAT and AMCS-TCN, on XRF55 and SSHAR-ESP.

## Layout

| Path | Content |
|---|---|
| `main.py` | train / evaluate one model (`--model`, `--dataset`, `--split_mode`, `--case_split`, ...) |
| `ablation.py` | run WiFormer variants (`python ablation.py --model=wiformer_v6 --list`) |
| `train.py`, `metrics.py`, `datasets.py` | training loop, metrics, data loaders and splits |
| `models/` | WiFormer (`wiformer_v6.py`) and baselines (`resnet1d.py`, `cnn_gru.py`, `that.py`, `amcs_tcn.py`); older models kept for reference |
| `analysis/` | result tables and analyses (`summarize_*.py`, `eval_transfer.py`, `eval_rx_drop.py`, ...) |
| `kaggle/` | Kaggle notebook cells used to run the experiments |

`data/`, `results/` and `docs/` are not tracked.

## Run

```
pip install -r requirements.txt
python main.py --dataset xrf55 --model wiformer_v6 --split_mode user --case_split 0 --data_root <XRF55 scene folders, comma-separated>
python analysis/summarize_xrf55.py --root results/v7/xrf55/cross_user
```
