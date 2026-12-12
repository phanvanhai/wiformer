"""
datasets.py

Unified dataset loader for WiFi HAR Benchmark

Supported datasets
------------------
1. UT_HAR
2. SSHAR_ESP
3. SSHAR_asus
4. XRF55
"""

from pathlib import Path
import os
import glob
import re

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import torch
import torch.nn.functional as F

from torch.utils.data import Dataset
from torch.utils.data import DataLoader


# SSHAR splits are train:val:test = 6:2:2 (same as CodeForPaper/benchmark, experiment plan v2).
# Split modes:
#   "repeat"    : by repetition index (SSHAR 6:2:2; XRF55 rep 1-12 / 13-14 / 15-20, see XRF55 below)
#   "user"      : cross-user 5-fold (SSHAR: 6 / 2 / 2 subjects; XRF55: 18 / 6 / 6 subjects of scene 1)
#   "position"  : SSHAR only, cross-position 4-fold: test = the 2 positions POSITION_FOLDS[case_split]
#                 (every subject), rest train:val = 3:1 (stratified, seed 42)
SPLIT_MODES = ("repeat", "user", "position")
POSITION_FOLDS = ((1, 3), (2, 4), (5, 7), (6, 8))   # test positions of fold 0..3
DEFAULT_SPLIT_MODE = "repeat"


def _check_split_mode(split_mode):
    split_mode = (split_mode or DEFAULT_SPLIT_MODE).lower()
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"split_mode must be one of {SPLIT_MODES}, got '{split_mode}'")
    return split_mode


# ---- SSHAR: fixed train/val/test rules (docs/notes/SSHAR_ESP_protocol.md, 6:2:2) ----
# repeat and user both give 3840 / 1280 / 1280 samples.
SSHAR_ALL_SUBJECTS = [1, 2, 3, 4, 9, 10, 11, 12, 13, 14]
# Cross-user 5-fold: the 10 subjects form 5 disjoint pairs. Fold f: test = pair f,
# val = pair (f + 1) % 5, train = the other 6 subjects -> every subject is tested exactly once
# and used for validation exactly once.
SSHAR_USER_PAIRS = [(13, 14), (2, 10), (3, 11), (1, 9), (4, 12)]


def sshar_repeat_split_of(pos, direction, rep):
    """By repetition, 6:2:2. Per (subject, action) 80 recordings -> 48 / 16 / 16.
    dir00 (10 reps)        : rep 1-6 train, rep 7-8 val, rep 9-10 test
    dir01 / dir02 (5 reps) : rep 1-3 train, rep 4 val, rep 5 test (both directions)
    Identical to v2_split_of in CodeForPaper/benchmark."""
    if direction == 0:
        return "test" if rep > 8 else "val" if rep > 6 else "train"
    return "test" if rep == 5 else "val" if rep == 4 else "train"


def sshar_user_folds(user_case=0):
    """(train, val, test) subject lists of cross-user fold `user_case` (0..4)."""
    n = len(SSHAR_USER_PAIRS)
    if not 0 <= user_case < n:
        raise ValueError(f"SSHAR cross-user: case_split must be in 0..{n - 1}, got {user_case}")
    test, val = list(SSHAR_USER_PAIRS[user_case]), list(SSHAR_USER_PAIRS[(user_case + 1) % n])
    train = [s for s in SSHAR_ALL_SUBJECTS if s not in test + val]
    return train, val, test


def sshar_user_split_of(subject_id, user_case=0):
    """Cross-user 5-fold, 6:2:2 (6 train / 2 val / 2 test subjects), see SSHAR_USER_PAIRS."""
    _, val, test = sshar_user_folds(user_case)
    return "test" if subject_id in test else "val" if subject_id in val else "train"


# ---- Splits with a held-out test part (SSHAR position) ----
#   test = held-out users/positions; the rest is split train:val = 6:2 (3:1),
#   stratified by class, with its own fixed seed (identical across runs/models).
SPLIT_RATIO = (6, 2, 2)
SPLIT_SEED = 42


def _assign_splits(labels, held_out, carve_test, ratio=SPLIT_RATIO, seed=SPLIT_SEED):
    """Return an array of 'train' / 'val' / 'test', one per sample.

    labels   : class index per sample (samples must be in a deterministic order)
    held_out : True if the sample is already test (user / position split)
    carve_test : True for 'repeat' (test is a random 1/9); False for user /
                 position (test = held_out only, rest split train:val)
    """
    labels = np.asarray(labels)
    held_out = np.asarray(held_out, dtype=bool)
    out = np.full(len(labels), "train", dtype=object)
    out[held_out] = "test"

    n_train, n_val, n_test = ratio
    if not carve_test:
        n_test = 0  # test already fixed, only carve val out of the rest
    total = n_train + n_val + n_test

    rng = np.random.RandomState(seed)
    for c in np.unique(labels):
        idx = np.where((labels == c) & ~held_out)[0]
        rng.shuffle(idx)
        k_test = int(round(len(idx) * n_test / total))
        k_val = int(round(len(idx) * n_val / total))
        out[idx[:k_test]] = "test"
        out[idx[k_test:k_test + k_val]] = "val"
    return out

# ============================================================
# Default configuration
# ============================================================

DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 0
DEFAULT_PIN_MEMORY = True

# Keep only the requested classes in the benchmark.
# Labels are remapped to contiguous indices 0..5 for PyTorch.
DEFAULT_SELECTED_LABELS = (1, 2, 3, 4, 5, 6, 7, 8)
DEFAULT_LABEL_MAP = {
    label: idx for idx, label in enumerate(DEFAULT_SELECTED_LABELS)
}

# SSHAR: 7 classes. lie_still (act05) and empty (act08) are merged into one "static"
# (no-action) class: after the per-channel mean removal they differ only by noise.
# act -> class: sit_down 0, stand_up 1, pick_up 2, fall 3, walk 4, run 5, static 6
SSHAR_LABEL_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 5: 6, 8: 6}

INTEL_30_SUBCARRIERS = [
    -28, -26, -24, -22, -20, -18, -16, -14,
    -12, -10, -8, -6, -4, -2,
    -1, 1, 3, 5, 7, 9, 11, 13,
    15, 17, 19, 21, 23, 25, 27, 28
]

# Map signed subcarrier -> index 0..55
INTEL_30_INDICES = [
    sc + 28 if sc < 0 else sc + 27
    for sc in INTEL_30_SUBCARRIERS
]

# ============================================================
# Utility
# ============================================================

def scan_folders(root: Path, prefix: str):
    """
    Scan folders with given prefix.

    Example
    -------
    scan_folders(data_root, "room")
        -> ["room_01","room_02"]

    scan_folders(room_path, "subject")
        -> ["subject_01",...]
    """

    if not root.exists():
        return []

    folders = []

    for item in sorted(root.iterdir()):

        if item.is_dir() and item.name.startswith(prefix):
            folders.append(item.name)

    return folders


# ============================================================
#                    UT_HAR
# ============================================================

class UTHARDataset(Dataset):
    """
    UT_HAR Dataset

    Folder structure

    UT_HAR
    ├── data
    │     train_data.csv
    │     val_data.csv
    │     test_data.csv
    │
    └── label
          train_label.csv
          val_label.csv
          test_label.csv

    Parameters
    ----------
    root_dir

    split
        train
        val
        test

    normalize

    norm_type
        minmax        per sample: (x - min(x)) / (max(x) - min(x))  (default)
        minmax_train  global: (x - min_train) / (max_train - min_train), one min / max over
                      the whole TRAIN split, applied to every split (as AMCS-TCN 'minmax')
        zscore

    mean,std
        only used for zscore
    data_min,data_max
        only used for minmax_train
    """

    def __init__(
        self,
        root_dir,
        split="train",
        normalize=True,
        norm_type="minmax",
        mean=None,
        std=None,
        data_min=None,
        data_max=None,
        shape_option="2d",
        layout="transpose",
    ):

        self.root_dir = Path(root_dir)
        self.split = split                            # train | val | test | val_test (X_val + X_test merged)
        if layout not in ("transpose", "reshape"):
            raise ValueError(f"UT_HAR layout must be 'transpose' or 'reshape', got {layout!r}")
        # transpose: (N, 250, 90) -> (N, 90 channels, 250 time) ; reshape: data.reshape(N, 90, 250) as the
        # BiMamba code (KUSTTHY), which mixes time and channels (only for checking that paper's protocol)
        self.layout = layout
        if layout == "reshape" and (shape_option != "2d" or (normalize and norm_type == "sample")):
            raise ValueError("UT_HAR layout='reshape' has no (antenna, sub) axes: only 2d input, no 'sample' norm")
        self.normalize = normalize
        self.norm_type = norm_type
        self.mean = mean
        self.std = std
        self.data_min = data_min
        self.data_max = data_max
        if shape_option not in ("2d", "3d"):
            raise ValueError(f"UT_HAR shape_option must be '2d' or '3d', got {shape_option!r}")
        self.shape_option = shape_option              # 2d: (90, T) ; 3d: (3 antennas, 30 sub, T)

        self.X = None
        self.y = None

        self.load_data()

    # --------------------------------------------------------

    def _find_ut_har_dir(self, split=None):
        """
        Locate the folder that contains data/X_{split}.csv and label/y_{split}.csv.
        Accepts root_dir pointing at the parent of UT_HAR, at UT_HAR itself,
        or anywhere above it (e.g. a Kaggle input dir with nested folders).
        """
        fname = f"X_{split or self.split}.csv"
        for cand in (self.root_dir / "UT_HAR", self.root_dir):
            if (cand / "data" / fname).exists():
                return cand

        if self.root_dir.exists():
            for hit in sorted(self.root_dir.rglob(fname)):
                if hit.parent.name == "data":
                    return hit.parent.parent

        raise FileNotFoundError(
            f"Could not find data/{fname} under '{self.root_dir}'. "
            f"Check --data_root (it should point at the UT_HAR folder or one of its parents)."
        )

    def load_data(self):
        splits = ["val", "test"] if self.split == "val_test" else [self.split]
        xs, ys = zip(*(self._load_split(s) for s in splits))
        self.X = np.concatenate(xs).astype(np.float32)
        self.y = np.concatenate(ys).astype(np.int64)

    def _load_split(self, split):
        base = self._find_ut_har_dir(split)
        data_file = base / "data" / f"X_{split}.csv"
        label_file = base / "label" / f"y_{split}.csv"

        if not label_file.exists():
            raise FileNotFoundError(label_file)

        with open(data_file, "rb") as f:
            x = np.load(f)

        # Raw data shape: (N, 250, 90) = (N, time, subcarrier)
        # Transpose to (N, 90, 250) = (N, subcarrier, time)
        # to match model input format (C, T)
        x = x.transpose(0, 2, 1) if self.layout == "transpose" else x.reshape(len(x), 90, 250)

        with open(label_file, "rb") as f:
            y = np.load(f)

        # one-hot -> class index
        if len(y.shape) > 1:
            y = np.argmax(y, axis=1)
        return x, y

    # --------------------------------------------------------
    def __len__(self):
        return len(self.X)
    
    # --------------------------------------------------------
    def __getitem__(self, idx):
        x = self.X[idx].copy()
        if self.normalize and self.norm_type == "sample":
            # per-sample normalisation = WiFormer v6 --norm=sub on UT_HAR (1 RX x 3 antennas x 30 sub,
            # antenna-major): minus the time mean of every (ant, sub), / one std per antenna over (sub, T),
            # ddof=1, + 1e-6
            a = x.reshape(3, 30, -1)
            a = a - a.mean(axis=-1, keepdims=True)
            std = a.reshape(3, -1).std(axis=-1, ddof=1)
            x = (a / (std[:, None, None] + 1e-6)).reshape(90, -1)
        elif self.normalize:
            if self.norm_type == "minmax":
                xmin = x.min()
                xmax = x.max()
                x = (
                    x - xmin
                ) / (
                    xmax - xmin + 1e-8
                )
            elif self.norm_type == "minmax_train":
                if self.data_min is None or self.data_max is None:
                    raise ValueError("data_min / data_max (train split) required for minmax_train")
                x = (x - self.data_min) / (self.data_max - self.data_min)
            elif self.norm_type == "zscore":
                if self.mean is None or self.std is None:
                    raise ValueError(
                        "mean/std required for zscore"
                    )
                x = (
                    x - self.mean
                ) / (
                    self.std + 1e-8
                )
            else:
                raise ValueError(
                    f"Unknown norm_type {self.norm_type}"
                )

        if self.shape_option == "3d":
            x = x.reshape(3, 30, -1)                  # (antenna, sub, T), antenna-major
        x = torch.from_numpy(np.ascontiguousarray(x)).float()
        y = int(self.y[idx])

        return x, y


# ============================================================
# compute mean/std for UT_HAR
# ============================================================
def compute_ut_har_mean_std(root_dir):
    """
    Compute global mean/std
    using TRAIN split only.

    Only used when norm_type='zscore'
    """

    dataset = UTHARDataset(
        root_dir=root_dir,
        split="train",
        normalize=False,
    )

    total_sum = 0.0
    total_sq = 0.0
    total_count = 0

    for x, _ in dataset:
        x = x.numpy().astype(np.float64)
        total_sum += x.sum()
        total_sq += np.square(x).sum()
        total_count += x.size

    mean = total_sum / total_count

    std = np.sqrt(
        total_sq / total_count - mean ** 2
    )

    print(f"UT_HAR train mean / std = {mean:.6f} / {std:.6f}")

    return mean, std


# ============================================================
#               Base SSHAR Dataset
# ============================================================
class _SSHARDatasetBase(Dataset):
    """
    Internal SSHAR dataset.

    Do not use directly.

    Use

        SSHAR_ESP_Dataset

    or

        SSHAR_ASUS_Dataset
    """

    pattern = re.compile(
        r"act(\d+)_pos(\d+)_dir(\d+)_rep(\d+)"
    )
    # --------------------------------------------------------

    def __init__(
        self,
        root_dir,
        device,
        signal="amp",
        split="train",
        case_split = 0,
        split_mode=DEFAULT_SPLIT_MODE,
        shape_option="2d",
        normalize=True,
        norm_type="zscore",
        mean=None,
        std=None,
        target_time=None,
        rooms=None,
        data_min=None,
        data_max=None,
        subjects=None,
        rx_list=None,
        intel_shape=False,
        allowed_labels=None,
    ):

        self.root_dir = Path(root_dir)
        self.device = device
        self.signal = signal
        self.split = split
        self.case_split = case_split
        self.split_mode = _check_split_mode(split_mode)
        self.shape_option = shape_option
        self.normalize = normalize
        self.norm_type = norm_type
        self.mean = mean
        self.std = std
        self.data_min = data_min                      # norm_type="minmax_train": train min / max
        self.data_max = data_max
        self.target_time = target_time
        self.intel_shape = intel_shape
        self.allowed_labels = tuple(DEFAULT_SELECTED_LABELS) if allowed_labels is None else tuple(allowed_labels)
        self.label_map = {label: SSHAR_LABEL_MAP[label] for label in self.allowed_labels}
        # ----------------------------------------
        if rooms is None:
            rooms = scan_folders(
                self.root_dir,
                "room",
            )

        self.rooms = rooms

        # ----------------------------------------
        if rx_list is None:
            rx_list = [
                "rx_00",
                "rx_01",
                "rx_02",
            ]
        self.rx_list = rx_list

        # ----------------------------------------
        if subjects is None:
            subjects = []
            for room in self.rooms:
                base = (
                    self.root_dir /
                    room /
                    self.device /
                    self.rx_list[0]
                )

                subjects.extend(
                    scan_folders(
                        base,
                        "subject",
                    )
                )

            subjects = sorted(
                list(
                    set(subjects)
                )
            )

        self.subjects = subjects

        # ----------------------------------------

        self.samples = []
        self.build_index()

    # --------------------------------------------------------
    def build_index(self):

        """
        Build sample index.

        Only scan RX00.

        Store all RX file paths.

        samples[i] =

        {
            "label":0,
            "files":[
                rx00,
                rx01,
                rx02
            ]
        }
        """
        self.samples.clear()
        for room in self.rooms:
            for subject in self.subjects:
                folder = (
                    self.root_dir /
                    room /
                    self.device /
                    self.rx_list[0] /
                    subject
                )

                if not folder.exists():
                    continue

                for file in sorted(
                    folder.iterdir()
                ):
                    if not file.name.startswith(
                        self.signal
                    ):
                        continue

                    m = self.pattern.search(
                        file.name
                    )
                    if m is None:
                        continue

                    act = int(m.group(1))
                    pos = int(m.group(2))
                    direction = int(m.group(3))
                    rep = int(m.group(4))

                    if act not in self.label_map:
                        continue

                    
                    fixed = None   # split given directly by the protocol
                    held_out = False
                    if self.split_mode == "repeat":
                        # Theo lan lap, 6:2:2
                        fixed = sshar_repeat_split_of(pos, direction, rep)
                    elif self.split_mode == "position":
                        # Chia theo vi tri: giu lai 2/8 vi tri lam test, phan con lai train:val = 3:1
                        held_out = pos in POSITION_FOLDS[self.case_split]
                    else:
                        # Theo nguoi, 6 / 2 / 2 nguoi
                        fixed = sshar_user_split_of(int(subject.split("_")[1]), self.case_split)

                    rx_files = []

                    for rx in self.rx_list:
                        rx_files.append(
                            self.root_dir
                            / room
                            / self.device
                            / rx
                            / subject
                            / file.name
                        )

                    self.samples.append(
                        {
                            "label": self.label_map[act],
                            "room": room,
                            "subject": subject,
                            "pos": pos,
                            "dir": direction,
                            "rep": rep,
                            "files": rx_files,
                            "held_out": held_out,
                            "fixed": fixed,
                        }
                    )

        if self.split_mode == "position":
            splits = _assign_splits(
                [s["label"] for s in self.samples],
                [s["held_out"] for s in self.samples],
                carve_test=False,
            )
        else:
            splits = [s["fixed"] for s in self.samples]
        self.samples = [s for s, sp in zip(self.samples, splits) if sp == self.split]

        # ESP: keep the whole split in RAM (one read of every file instead of one per epoch;
        # ~0.67 MB / sample, ~4.3 GB for the 6400 samples of room_02). ASUS (4 antennas) is
        # ~4x larger and stays on disk.
        self.cache = None
        if self.device == "esp" and self.samples:
            t0 = time.time()
            first = self._read(self.samples[0])
            self.cache = np.empty((len(self.samples),) + first.shape, dtype=np.float32)
            self.cache[0] = first
            for i, s in enumerate(self.samples[1:], start=1):
                self.cache[i] = self._read(s)
            print(f"[SSHAR] {self.split}: {len(self.samples)} samples cached in RAM "
                  f"({self.cache.nbytes / 2 ** 30:.2f} GB, {time.time() - t0:.0f} s)")

    # --------------------------------------------------------
    def __len__(self):
        return len(self.samples)

    # --------------------------------------------------------
    @staticmethod
    def _read(sample):
        # Stack RX -> ESP: (3, 1, 56, T) ; ASUS: (3, 4, 56, T)
        return np.stack([np.load(file).astype(np.float32) for file in sample["files"]])

    # --------------------------------------------------------
    def __getitem__(self, idx):
        sample = self.samples[idx]
        x = self.cache[idx] if self.cache is not None else self._read(sample)

        # ============================================================
        # Intel shape
        # ============================================================
        if self.intel_shape:
            # Select antennas
            if self.device == "esp":
                # ESP32: 1 antenna
                antenna_indices = [0]
            elif self.device == "asus":
                # ASUS: keep antenna 0, 1, 3
                antenna_indices = [0,1,2,3]
            else:
                raise ValueError(
                    f"Unknown device: {self.device}"
                )
            x = x[:, antenna_indices, :, :]
            # Select 30 Intel-like subcarriers
            # x = x[:, :, INTEL_30_INDICES, :]

        # --------------------------------------------------
        # Per-sample normalisation (norm_type="sample"): same formula as WiFormer v6 --norm=sub
        # (models/wiformer_v6.py, preprocess), on (rx, ant, sub, T) before the 2d / 3d reshape:
        # minus the time mean of every (rx, ant, sub), / one std per (rx, ant) over (sub, T), ddof=1, + 1e-6
        # --------------------------------------------------
        if self.normalize and self.norm_type == "sample":
            x = x - x.mean(axis=-1, keepdims=True)
            std = x.reshape(x.shape[0], x.shape[1], -1).std(axis=-1, ddof=1)
            x = x / (std[:, :, None, None] + 1e-6)

        # --------------------------------------------------
        # Shape
        # --------------------------------------------------
        if self.shape_option == "2d":
            # (rx, antenna, sub, time)
            # -> (rx * antenna * sub, time)
            x = x.reshape(
                -1,
                x.shape[-1]
            )
        elif self.shape_option == "3d":
            # (rx, antenna, sub, time)
            # -> (rx * antenna, sub, time)
            rx, antenna, sub, time_len = x.shape
            x = x.reshape(
                rx * antenna,
                sub,
                time_len
            )
        else:
            raise ValueError(
                f"Unknown shape_option: {self.shape_option}"
            )

        # --------------------------------------------------
        # Normalization
        # --------------------------------------------------
        if self.normalize:
            if self.norm_type == "zscore":
                if self.mean is None or self.std is None:
                    raise ValueError(
                        "mean/std required for zscore"
                    )
                x = (
                    x - self.mean
                ) / (
                    self.std + 1e-8
                )
            elif self.norm_type == "minmax":
                xmin = x.min()
                xmax = x.max()
                x = (
                    x - xmin
                ) / (
                    xmax - xmin + 1e-8
                )
            elif self.norm_type == "minmax_train":
                # one global min / max over the TRAIN split of the fold (as AMCS-TCN 'minmax')
                if self.data_min is None or self.data_max is None:
                    raise ValueError("data_min / data_max (train split) required for minmax_train")
                x = (x - self.data_min) / (self.data_max - self.data_min)
            elif self.norm_type == "sample":
                pass                                  # already applied before the reshape
            else:
                raise ValueError(
                    f"Unknown norm_type {self.norm_type}"
                )

        x = torch.from_numpy(x).float()

        if self.target_time is not None and x.ndim in (2, 3) and x.shape[-1] != self.target_time:
            x = F.adaptive_max_pool1d(x, output_size=self.target_time)

        y = sample["label"]
        return x, y


# ============================================================
# SSHAR ESP
# ============================================================

class SSHAR_ESP_Dataset(_SSHARDatasetBase):
    def __init__(
        self,
        root_dir,
        signal="amp",
        split="train",
        case_split = 0,
        split_mode=DEFAULT_SPLIT_MODE,
        shape_option="2d",
        normalize=True,
        norm_type="zscore",
        mean=None,
        std=None,
        target_time=None,
        rooms=None,
        data_min=None,
        data_max=None,
        subjects=None,
        rx_list=None,
        intel_shape=False,
        allowed_labels=None,
    ):
        super().__init__(
            root_dir=root_dir,
            device="esp",
            signal=signal,
            split=split,
            case_split = case_split,
            split_mode=split_mode,
            shape_option=shape_option,
            normalize=normalize,
            norm_type=norm_type,
            mean=mean,
            std=std,
            target_time=target_time,
            rooms=rooms,
            data_min=data_min,
            data_max=data_max,
            subjects=subjects,
            rx_list=rx_list,
            intel_shape=intel_shape,
            allowed_labels=allowed_labels,
        )

# ============================================================
# SSHAR asus
# ============================================================
class SSHAR_ASUS_Dataset(_SSHARDatasetBase):
    def __init__(
        self,
        root_dir,
        signal="amp",
        split="train",
        case_split = 0,
        split_mode=DEFAULT_SPLIT_MODE,
        shape_option="2d",
        normalize=True,
        norm_type="zscore",
        mean=None,
        std=None,
        target_time=None,
        rooms=None,
        data_min=None,
        data_max=None,
        subjects=None,
        rx_list=None,
        intel_shape=False,
        allowed_labels=None,
    ):
        super().__init__(
            root_dir=root_dir,
            device="asus",
            signal=signal,
            split=split,
            case_split = case_split,
            split_mode=split_mode,
            shape_option=shape_option,
            normalize=normalize,
            norm_type=norm_type,
            mean=mean,
            std=std,
            target_time=target_time,
            rooms=rooms,
            data_min=data_min,
            data_max=data_max,
            subjects=subjects,
            rx_list=rx_list,
            intel_shape=intel_shape,
            allowed_labels=allowed_labels,
        )

# ============================================================
# Compute SSHAR mean/std
# ============================================================
def compute_sshar_mean_std(dataset):
    """
    Parameters
    ----------
    dataset

        SSHAR_ESP_Dataset
        or
        SSHAR_ASUS_Dataset

        normalize=False
    """

    total_sum = 0.0
    total_sq = 0.0
    total_count = 0

    for x, _ in dataset:
        x = x.numpy().astype(np.float64)
        total_sum += x.sum()
        total_sq += np.square(x).sum()
        total_count += x.size

    mean = total_sum / total_count
    std = np.sqrt(
        total_sq / total_count - mean ** 2
    )

    print(f"SSHAR train mean / std = {mean:.6f} / {std:.6f}")

    return mean, std


def compute_sshar_min_max(dataset):
    """Global min / max of an SSHAR dataset built with normalize=False (TRAIN split of the fold)."""
    data_min, data_max = np.inf, -np.inf
    for x, _ in dataset:
        x = x.numpy()
        data_min = min(data_min, float(x.min()))
        data_max = max(data_max, float(x.max()))
    print(f"SSHAR minmax_train: min / max of the train split = {data_min:.6f} / {data_max:.6f}")
    return data_min, data_max


# ============================================================
# XRF55 (Wi-Fi modality)
# ============================================================
# Data: the processed .npy release, two Kaggle datasets (xrfdataset/xrf55 = Scene1 [11 subjects] + Scene2..4,
# whisperyi/xrf55-2 = Scene1_part2 [19 subjects]); only the folders named 'WiFi' are read.
#   file  <subject>_<action 1..55>_<rep 1..20>.npy, float64 (270, 1000): CSI amplitude, 1 TX -> 3 RX (Intel 5300)
#         x 3 antennas x 30 subcarriers, 200 Hz x 5 s
#   scene from the folder name: Scene1, Scene1_part2 -> 1; Scene2..4 -> 2..4
#   scene 1: subjects 1..30; scenes 2, 3, 4: 3 subjects each, whose IDs are reused from scene 1 (31 is new):
#            different recordings (checked: no identical file), so a scene-k file is never a scene-1 file
#   channel order (checked on the data, X0b / X0c): channel = RX*90 + sub*3 + ant, i.e. (RX, sub, ant) - not the
#            (RX, ant, sub) of the XRF55 Q&A. The loader permutes to (RX, ant, sub) like every other dataset.
#   zeros (0.027 %, isolated values) are kept.
# Classes: body14 = the 14 Body Motion actions 31..44 -> 0..13 (main); all55 = actions 1..55 -> 0..54.
# Splits (scene 1 only for train / val / test):
#   user   : the 30 subjects in ascending ID, 5 groups of 6 (XRF55_USER_GROUPS). Fold f: test = group f,
#            val = group (f + 1) % 5, train = the other 18 subjects.
#   repeat : every subject, rep 1-12 train / 13-14 val / 15-20 test (test = the XRF55 paper's test reps).
#   scene2 / scene3 / scene4 : every file of that scene (zero-shot evaluation, any split mode).
# Normalisation (in float32, before the float16 RAM cache):
#   sample : minus the time mean of every (rx, ant, sub), / one std per (rx, ant) over (sub, T), ddof=1, + 1e-6
#            (same formula as SSHAR / UT_HAR 'sample')
#   raw    : CSI amplitude as stored (as the XRF55 code)
# fs: 200 (as stored) or 100 (mean of every 2 consecutive points, before the normalisation).
# rx: the receivers kept (X5 RX ablation), e.g. (0,), (0, 2); default all 3. Selected before the normalisation
#     (the std is per (rx, ant), so the kept RX are normalised exactly as with 3 RX).
XRF55_N_RX, XRF55_N_SUB, XRF55_N_ANT = 3, 30, 3
XRF55_FS = 200
XRF55_CLASS_SETS = {"body14": tuple(range(31, 45)), "all55": tuple(range(1, 56))}
XRF55_USER_GROUPS = [list(range(6 * g + 1, 6 * g + 7)) for g in range(5)]   # [1..6], [7..12], ..., [25..30]
XRF55_SCENE_SPLITS = ("scene2", "scene3", "scene4")
XRF55_NORMS = ("sample", "raw")
XRF55_READ_THREADS = 16

_XRF55_INDEX = {}
_XRF55_NAME = re.compile(r"^(\d+)_(\d+)_(\d+)\.npy$")


def xrf55_user_folds(fold):
    """(train, val, test) subject lists of XRF55 cross-user fold `fold` (0..4), scene 1."""
    n = len(XRF55_USER_GROUPS)
    if not 0 <= fold < n:
        raise ValueError(f"XRF55 cross-user: case_split must be in 0..{n - 1}, got {fold}")
    test, val = XRF55_USER_GROUPS[fold], XRF55_USER_GROUPS[(fold + 1) % n]
    train = [s for g in XRF55_USER_GROUPS for s in g if s not in test + val]
    return train, val, test


def xrf55_repeat_split_of(rep):
    return "train" if rep <= 12 else ("val" if rep <= 14 else "test")


def xrf55_index(roots):
    """All Wi-Fi files under `roots` (list, or one string with roots separated by ','):
    {(scene, subject, action, rep): path}. Cached per process."""
    if isinstance(roots, (str, Path)):
        roots = [r for r in str(roots).split(",") if r.strip()]
    key = tuple(str(Path(r).resolve()) for r in roots)
    if key in _XRF55_INDEX:
        return _XRF55_INDEX[key]
    files = {}
    for r in roots:
        if not Path(r).is_dir():
            raise FileNotFoundError(f"XRF55: no folder {r}")
        for dirpath, _, fns in os.walk(r):
            if Path(dirpath).name.lower() != "wifi":
                continue
            m = re.search(r"Scene(\d)", dirpath)
            if m is None:
                raise ValueError(f"XRF55: cannot read the scene from {dirpath} (expected .../Scene<k>.../WiFi)")
            scene = int(m.group(1))
            for f in fns:
                mm = _XRF55_NAME.match(f)
                if mm:
                    k = (scene, *map(int, mm.groups()))
                    if k in files:
                        raise ValueError(f"XRF55: two files for {k}: {files[k]} and {os.path.join(dirpath, f)}")
                    files[k] = os.path.join(dirpath, f)
    if not files:
        raise RuntimeError(f"XRF55: no Wi-Fi file a_b_c.npy under {roots}")
    counts = {s: len({k[1] for k in files if k[0] == s}) for s in sorted({k[0] for k in files})}
    print(f"[XRF55] {len(files)} Wi-Fi files, subjects per scene: {counts}")
    _XRF55_INDEX[key] = files
    return files


def xrf55_check_rx(rx):
    """rx: None (all), '0,2', or a sequence of ints -> sorted tuple of distinct RX indices."""
    if rx is None:
        return tuple(range(XRF55_N_RX))
    if isinstance(rx, str):
        rx = [int(r) for r in rx.split(",") if r.strip()]
    rx = tuple(sorted(set(int(r) for r in rx)))
    if not rx or any(not 0 <= r < XRF55_N_RX for r in rx):
        raise ValueError(f"XRF55 rx must be a non-empty subset of 0..{XRF55_N_RX - 1}, got {rx}")
    return rx


def xrf55_load(path, fs=XRF55_FS, norm="sample", rx=None):
    """One file -> float32 (len(rx), ant, sub, T), channel order fixed, RX selected, resampled, normalised."""
    x = np.load(path).astype(np.float32)                              # (270, 1000) = (RX, sub, ant) x T
    x = x.reshape(XRF55_N_RX, XRF55_N_SUB, XRF55_N_ANT, -1).transpose(0, 2, 1, 3)   # -> (RX, ant, sub, T)
    x = x[list(xrf55_check_rx(rx))]
    if fs != XRF55_FS:
        f = XRF55_FS // fs
        x = x[..., : x.shape[-1] // f * f].reshape(*x.shape[:3], -1, f).mean(-1)
    if norm == "sample":
        x = x - x.mean(axis=-1, keepdims=True)
        std = x.reshape(x.shape[0], x.shape[1], -1).std(axis=-1, ddof=1)
        x = x / (std[:, :, None, None] + 1e-6)
    return np.ascontiguousarray(x)


class XRF55Dataset(Dataset):
    """XRF55 Wi-Fi, see the notes above. Output x: (R*90, T) for shape_option='2d', (R*3, 30, T) for '3d'
    (R = len(rx); channel = (rx * 3 + ant) * 30 + sub, i.e. (RX, antenna, subcarrier)); y: class index.
    samples[i] = {scene, subject, action, rep, label, path}. The whole split is cached in RAM as float16."""

    def __init__(self, root_dir, split="train", case_split=0, split_mode="user", classes="body14",
                 norm_type="sample", fs=XRF55_FS, shape_option="2d", rx=None):
        self.split, self.case_split = split, case_split
        self.rx = xrf55_check_rx(rx)
        self.split_mode = _check_split_mode(split_mode)
        if self.split_mode == "position":
            raise ValueError("split_mode='position' is only available for SSHAR")
        if classes not in XRF55_CLASS_SETS:
            raise ValueError(f"XRF55 classes must be one of {list(XRF55_CLASS_SETS)}, got {classes!r}")
        if norm_type not in XRF55_NORMS:
            raise ValueError(f"XRF55 norm_type must be one of {XRF55_NORMS}, got {norm_type!r}")
        if fs not in (200, 100):
            raise ValueError(f"XRF55 fs must be 200 or 100, got {fs}")
        if shape_option not in ("2d", "3d"):
            raise ValueError(f"XRF55 shape_option must be '2d' or '3d', got {shape_option!r}")
        self.classes, self.norm_type, self.fs, self.shape_option = classes, norm_type, fs, shape_option
        self.label_map = {a: i for i, a in enumerate(XRF55_CLASS_SETS[classes])}

        if split in XRF55_SCENE_SPLITS:
            keep = lambda sc, subj, rep: sc == int(split[-1])
        elif split in ("train", "val", "test"):
            if self.split_mode == "user":
                members = dict(zip(("train", "val", "test"), xrf55_user_folds(case_split)))[split]
                keep = lambda sc, subj, rep: sc == 1 and subj in members
            else:
                keep = lambda sc, subj, rep: sc == 1 and xrf55_repeat_split_of(rep) == split
        else:
            raise ValueError(f"XRF55 split must be train / val / test / {' / '.join(XRF55_SCENE_SPLITS)}, got {split!r}")
        files = xrf55_index(root_dir)
        self.samples = [dict(scene=sc, subject=subj, action=a, rep=rep, label=self.label_map[a], path=p)
                        for (sc, subj, a, rep), p in sorted(files.items())
                        if a in self.label_map and keep(sc, subj, rep)]
        if not self.samples:
            raise RuntimeError(f"XRF55 {split}: 0 samples (split_mode={split_mode}, case_split={case_split})")

        t0 = time.time()
        T = np.load(self.samples[0]["path"], mmap_mode="r").shape[-1] // (XRF55_FS // fs)
        self.cache = np.empty((len(self.samples), len(self.rx), XRF55_N_ANT, XRF55_N_SUB, T), dtype=np.float16)

        def fill(i):
            self.cache[i] = xrf55_load(self.samples[i]["path"], fs, norm_type, self.rx)

        with ThreadPoolExecutor(XRF55_READ_THREADS) as ex:
            list(ex.map(fill, range(len(self.samples))))
        print(f"[XRF55] {split}: {len(self.samples)} samples, RX {list(self.rx)}, subjects {sorted({s['subject'] for s in self.samples})}"
              f" | cached {self.cache.nbytes / 2 ** 30:.2f} GB float16 in {time.time() - t0:.0f} s")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.cache[idx].astype(np.float32)                        # (RX, ant, sub, T)
        x = x.reshape(-1, x.shape[-1]) if self.shape_option == "2d" else x.reshape(-1, XRF55_N_SUB, x.shape[-1])
        return torch.from_numpy(x), self.samples[idx]["label"]


# ============================================================
# DataLoader
# ============================================================

def create_dataloader(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size=DEFAULT_BATCH_SIZE,
    num_workers=DEFAULT_NUM_WORKERS,
    pin_memory=DEFAULT_PIN_MEMORY,
):

    def make(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return make(train_dataset, True), make(val_dataset, False), make(test_dataset, False)


# ============================================================
# Unified Loader
# ============================================================
def load_dataset(
    name,
    root_dir,
    batch_size=DEFAULT_BATCH_SIZE,
    normalize=True,
    norm_type=None,
    **kwargs
):
    """
    Build train / val / test loaders.

    Split:
      All splits 6:2:2 (as CodeForPaper/benchmark, experiment plan v2):
      SSHAR repeat    -> by repetition (3840 / 1280 / 1280)
      SSHAR user      -> 6 / 2 / 2 subjects (case 0..4), 3840 / 1280 / 1280
      SSHAR position  -> test = positions POSITION_FOLDS[case] (2/8, fold 0..3), rest train:val = 3:1
      XRF55 user      -> scene 1, 18 / 6 / 6 subjects (case 0..4), see XRF55_USER_GROUPS
      XRF55 repeat    -> scene 1, rep 1-12 / 13-14 / 15-20
      XRF55 also returns info["extra_loaders"] = {"scene2": ..., "scene3": ..., "scene4": ...}
      ut_har          -> the dataset's own X_train / X_val / X_test files

    The best epoch is chosen on val; test is only used for the final report.

    kwargs: case_split, split_mode, shape_option, target_time, intel_shape, allowed_labels;
            XRF55: xrf_classes ('body14' | 'all55'), xrf_fs (200 | 100), norm_type 'sample' | 'raw'.
    SSHAR: 7 classes (lie_still + empty = "static"), see SSHAR_LABEL_MAP.
    """

    name = name.lower()
    shape_option = kwargs.get("shape_option", "2d")
    target_time = kwargs.get("target_time", None)
    intel_shape = kwargs.get("intel_shape", False)
    allowed_labels = kwargs.get("allowed_labels", DEFAULT_SELECTED_LABELS)
    case_split = kwargs.get("case_split", 0)
    split_mode = _check_split_mode(kwargs.get("split_mode", DEFAULT_SPLIT_MODE))
    ratio = ":".join(map(str, SPLIT_RATIO))
    sshar = name.lower().startswith("sshar")
    if sshar:
        print("Labels = 7 (lie_still + empty merged into 'static' = class 6)")
    if name.lower() == "ut_har":
        print("Split = UT_HAR's own X_train / X_val / X_test (split_mode ignored)")
    elif split_mode == "repeat" and sshar:
        print("Split mode = repeat (6:2:2 by repetition: dir00 rep1-6/7-8/9-10; "
              "dir01/02 rep1-3/4/5 of both directions)")
    elif split_mode == "user" and sshar:
        train_u, val_u, test_u = sshar_user_folds(case_split)
        print(f"Split mode = user (5-fold, 6:2:2), fold = {case_split} | "
              f"train: {train_u} | val: {val_u} | test: {test_u}")
    elif split_mode == "repeat" and name == "xrf55":
        print("Split mode = repeat (scene 1, every subject: rep 1-12 / 13-14 / 15-20)")
    elif split_mode == "user" and name == "xrf55":
        train_u, val_u, test_u = xrf55_user_folds(case_split)
        print(f"Split mode = user (scene 1, 5-fold), fold = {case_split} | "
              f"train: {train_u} | val: {val_u} | test: {test_u}")
    elif split_mode == "position":
        if not 0 <= case_split < len(POSITION_FOLDS):
            raise ValueError(f"split_mode=position needs case_split in 0..{len(POSITION_FOLDS) - 1}")
        print(f"Split mode = position, fold = {case_split} "
              f"(test positions: {POSITION_FOLDS[case_split]}, "
              f"rest train:val = 3:1, stratified, seed={SPLIT_SEED})")

    # =======================================================
    # UT_HAR
    # =======================================================
    if name == "ut_har":
        if norm_type is None:
            norm_type = "minmax"

        mean = std = data_min = data_max = None
        if normalize and norm_type == "zscore":
            mean, std = compute_ut_har_mean_std(
                root_dir
            )
        if normalize and norm_type == "minmax_train":
            # one global min / max over the TRAIN split (as AMCS-TCN 'minmax')
            x_train = UTHARDataset(root_dir=root_dir, split="train", normalize=False).X
            data_min, data_max = float(x_train.min()), float(x_train.max())
            print(f"UT_HAR minmax_train: min / max of the train split = {data_min:.6f} / {data_max:.6f}")

        def make(split):
            return UTHARDataset(
                root_dir=root_dir,
                split=split,
                normalize=normalize,
                norm_type=norm_type,
                mean=mean,
                std=std,
                data_min=data_min,
                data_max=data_max,
                shape_option=kwargs.get("shape_option", "2d"),
                layout=kwargs.get("ut_har_layout", "transpose"),
            )

    # =======================================================
    # SSHAR ESP / ASUS
    # =======================================================
    elif name in ("sshar_esp", "sshar_asus"):
        cls = SSHAR_ESP_Dataset if name == "sshar_esp" else SSHAR_ASUS_Dataset
        if norm_type is None:
            norm_type = "zscore"

        common = dict(
            root_dir=root_dir,
            case_split=case_split,
            split_mode=split_mode,
            shape_option=shape_option,
            target_time=target_time,
            intel_shape=intel_shape,
            allowed_labels=allowed_labels,
        )

        mean = std = data_min = data_max = None
        # train statistics always on the raw (un-pooled) signal: the time pooling of target_time
        # (BiMamba) is applied after the normalisation, so every model sees the same normalised data
        # (identical to before when target_time is None). norm_type="sample" needs no statistics.
        stats_common = dict(common, target_time=None)
        if normalize and norm_type == "zscore":
            # mean/std from the TRAIN split only
            mean, std = compute_sshar_mean_std(cls(split="train", normalize=False, **stats_common))
        if normalize and norm_type == "minmax_train":
            # one global min / max over the TRAIN split only (as AMCS-TCN 'minmax')
            data_min, data_max = compute_sshar_min_max(cls(split="train", normalize=False, **stats_common))

        def make(split):
            return cls(
                split=split,
                normalize=normalize,
                norm_type=norm_type,
                mean=mean,
                std=std,
                data_min=data_min,
                data_max=data_max,
                **common,
            )

    # =======================================================
    # XRF55
    # =======================================================
    elif name == "xrf55":
        norm_type = norm_type or "sample"
        xrf = dict(root_dir=root_dir, case_split=case_split, split_mode=split_mode,
                   classes=kwargs.get("xrf_classes", "body14"), norm_type=norm_type,
                   fs=kwargs.get("xrf_fs", XRF55_FS), shape_option=shape_option,
                   rx=kwargs.get("xrf_rx"))
        print(f"XRF55: classes = {xrf['classes']} | norm = {norm_type} | fs = {xrf['fs']} Hz | "
              f"zero-shot sets: {', '.join(XRF55_SCENE_SPLITS)}")

        def make(split):
            return XRF55Dataset(split=split, **xrf)

    else:
        raise ValueError(
            f"Unknown dataset: {name}"
        )

    train_dataset = make("train")
    if name == "ut_har" and kwargs.get("ut_har_merge_val_test"):
        # protocol of the BiMamba code (KUSTTHY): X_val + X_test merged, used as both val and test
        # (checkpoint selection on the test data; only for checking that paper's number)
        val_dataset = test_dataset = make("val_test")
    else:
        val_dataset = make("val")
        test_dataset = make("test")

    # =======================================================
    for split_name, ds in (("train", train_dataset), ("val", val_dataset), ("test", test_dataset)):
        if len(ds) == 0:
            raise RuntimeError(
                f"[{name}] {split_name} split is empty (0 samples). "
                f"Check --data_root='{root_dir}' (files must exist under it, "
                f"named as expected), the allowed labels {tuple(allowed_labels)}, "
                f"and the split mode (split_mode={split_mode}, "
                f"case_split={case_split})."
            )

    train_loader, val_loader, test_loader = create_dataloader(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=batch_size,
    )
    extra_loaders = {}
    if name == "xrf55":
        # zero-shot sets (new scene; subjects new or reused IDs, see XRF55 notes), evaluated after training
        extra_loaders = {s: create_dataloader(ds, ds, ds, batch_size=batch_size)[1]
                         for s in XRF55_SCENE_SPLITS for ds in [make(s)]}

    # Handling info extraction
    x, _ = train_dataset[0]
    input_shape = tuple(x.shape)

    num_classes = len(set(train_dataset.y)) if isinstance(train_dataset, UTHARDataset) else len(set(s["label"] for s in train_dataset.samples))

    info = {
        "dataset": name,
        "input_shape": input_shape,
        "num_classes": num_classes,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "extra_loaders": extra_loaders,
    }

    return (
        train_loader,
        val_loader,
        test_loader,
        info,
    )
