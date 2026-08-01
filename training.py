"""
train.py -- fixed to match the released dataset.

The released CSVs use INTEGER labels 0..8 (see the project's Classes mapping) and
features ALREADY min-max normalized to [0, 1]. This script is the corrected form
of the original training sample, which had been written for a string-labeled,
unscaled variant of the data.
"""

import lightning
import pandas as pd
import torch
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks.model_checkpoint import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import minmax_scale
from torch.utils.data import Dataset, DataLoader

from mlp import MalwaresModelMLP

# --------------------------------------------------------------------------- #
# Canonical dataset constants
# --------------------------------------------------------------------------- #
CLASS_NAMES = {
    0: "normal", 1: "ransomware", 2: "thetick", 3: "bashlite", 4: "httpbackdoor",
    5: "beurk", 6: "backdoor", 7: "bdvl", 8: "xmrig",
}
NUM_CLASSES = len(CLASS_NAMES)                 # 9 -- fixed, never len(classes-in-split)
NAME_TO_INDEX = {v: k for k, v in CLASS_NAMES.items()}

# 31 features, selected BY NAME IN THIS ORDER so training and the on-device
# collector produce identical vectors. Names match the CSV headers exactly.
FEATURE_ORDER = [
    "madvise", "setgroups32", "statfs64", "seconds_RES_data", "getsockname",
    "connect", "block:block_unplug_KERN_data", "ext4:ext4_ext_rm_leaf", "socket",
    "jbd2:jbd2_handle_extend", "util", "write_kbs", "rename", "prlimit64",
    "write_merge", "dup2", "recv", "ext4:ext4_da_update_reserve_space_RES_data",
    "iowrite", "fchmod", "setitimer", "mkdir", "inotify_add_watch",
    "ext4:ext4_ext_remove_space_done", "pipe2",
    "writeback:sb_clear_inode_writeback_KERN_data", "brk", "shutdown",
    "getegid32", "iowritetime", "geteuid32",
]
N_FEATURES = len(FEATURE_ORDER)                # 31


# --------------------------------------------------------------------------- #
# Label handling
# --------------------------------------------------------------------------- #
def encode_labels(labels: pd.Series) -> pd.Series:
    """
    Return int64 class indices in 0..8.

    The released `label` column is already integer-encoded, so numeric input is
    validated and passed through. String names ('normal' or the prefixed
    '1_normal') are also accepted and mapped via the canonical CLASS_NAMES, so we
    never depend on sklearn LabelEncoder's alphabetical ordering.
    """
    if pd.api.types.is_numeric_dtype(labels):
        y = labels.astype("int64")
        bad = sorted(set(y.unique()) - set(CLASS_NAMES))
        if bad:
            raise ValueError(f"Label(s) {bad} outside canonical 0..8: {CLASS_NAMES}")
        return y

    def to_idx(s):
        s = str(s)
        name = s.split("_", 1)[-1] if s[:1].isdigit() else s  # '1_normal' -> 'normal'
        if name not in NAME_TO_INDEX:
            raise ValueError(f"Unknown label '{s}'")
        return NAME_TO_INDEX[name]

    return labels.map(to_idx).astype("int64")


# --------------------------------------------------------------------------- #
# Optional scaling (NOT used for the released set -- it is already scaled)
# --------------------------------------------------------------------------- #
def minmax_scale_features(df: pd.DataFrame, cols_to_exclude_from_scaling=None):
    """
    Column-wise min-max scaling for RAW/unscaled feature data only.

    WARNING: the released dataset is already globally min-max normalized. Do not
    call this on it -- recomputing min/max from a subset re-stretches columns and
    desyncs train vs. inference. Kept only for pipelines that start from raw data.
    """
    df = df.copy()
    excluded = None
    if cols_to_exclude_from_scaling:
        excluded = df[cols_to_exclude_from_scaling]
        df = df.drop(columns=cols_to_exclude_from_scaling)
    scaled = pd.DataFrame(minmax_scale(df, axis=0), columns=df.columns, index=df.index)
    if excluded is not None:
        scaled = pd.concat([scaled, excluded], axis=1)
    return scaled


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CustomeDataset(Dataset):
    def __init__(self, some_df: pd.DataFrame):
        feats = some_df[FEATURE_ORDER]  # enforce canonical column order
        self.x = torch.tensor(feats.values, dtype=torch.float32)
        # int64/long is REQUIRED by CrossEntropyLoss (the original uint8 crashes).
        self.labels = torch.tensor(some_df["label"].values, dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.labels[idx]


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(df: pd.DataFrame, batch_size=500, max_epochs=150, num_workers=7,
          lr=1e-3, already_scaled=True, fast_dev_run=False):
    df = df.copy()
    df.dropna(axis=0, how="any", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["label"] = encode_labels(df["label"])

    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing {len(missing)} feature(s): {missing}")
    vectors = df[FEATURE_ORDER + ["label"]]

    if not already_scaled:  # released data is already scaled -> default skips this
        vectors = minmax_scale_features(vectors, cols_to_exclude_from_scaling=["label"])

    train_df, val_df = train_test_split(
        vectors, test_size=0.2, random_state=42, stratify=vectors["label"])

    train_loader = DataLoader(CustomeDataset(train_df), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(CustomeDataset(val_df), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)

    monitor = "Validation/Accuracy"
    callbacks = [
        EarlyStopping(monitor=monitor, patience=5, verbose=True, mode="max"),
        # avoid '/' in the filename template (it becomes a path separator)
        ModelCheckpoint(save_top_k=1, monitor=monitor, mode="max",
                        filename="best-{epoch:02d}"),
    ]
    trainer = lightning.Trainer(
        max_epochs=max_epochs, callbacks=callbacks, enable_checkpointing=True,
        accelerator="auto",
        # TensorBoard is required: mlp.py logs the CM via add_figure().
        logger=TensorBoardLogger("./", name="mlp"),
        fast_dev_run=fast_dev_run,
    )
    model = MalwaresModelMLP(
        input_size=N_FEATURES,       # 31 (NOT the constructor default of 30)
        hidden_size1=128,            # paper head width (31 x 128 x 128 x 9)
        hidden_size2=128,
        output_size=NUM_CLASSES,     # 9 (NOT len(label_encoder.classes_))
        learning_rate=lr,
        seed=42,
    )
    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    return model, trainer


if __name__ == "__main__":
    import argparse
    import glob
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="CSV file, directory, or glob of the dataset")
    ap.add_argument("--num-workers", type=int, default=7)
    ap.add_argument("--rescale", dest="already_scaled", action="store_false",
                    help="Fit min-max here (only for UNscaled input data)")
    ap.add_argument("--fast-dev-run", action="store_true")
    args = ap.parse_args()

    path = args.data
    if os.path.isdir(path):
        path = os.path.join(path, "**", "*.csv")
    files = sorted(glob.glob(path, recursive=True))
    if not files:
        raise FileNotFoundError(f"No CSVs matched: {args.data}")
    frame = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)

    train(frame, num_workers=args.num_workers,
          already_scaled=args.already_scaled, fast_dev_run=args.fast_dev_run)