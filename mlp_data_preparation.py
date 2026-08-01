from pathlib import Path
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader


LABEL_COL = "label"
CLASS_NAMES = {
    0: "normal",
    1: "ransomware",
    2: "thetick",
    3: "bashlite",
    4: "httpbackdoor",
    5: "beurk",
    6: "backdoor",
    7: "bdvl",
    8: "xmrig",
}
NUM_CLASSES = len(CLASS_NAMES)  
 
FEATURE_ORDER = [
    "madvise",
    "setgroups32",
    "statfs64",
    "seconds_RES_data",
    "getsockname",
    "connect",
    "block:block_unplug_KERN_data",
    "ext4:ext4_ext_rm_leaf",
    "socket",
    "jbd2:jbd2_handle_extend",
    "util",
    "write_kbs",
    "rename",
    "prlimit64",
    "write_merge",
    "dup2",
    "recv",
    "ext4:ext4_da_update_reserve_space_RES_data",
    "iowrite",
    "fchmod",
    "setitimer",
    "mkdir",
    "inotify_add_watch",
    "ext4:ext4_ext_remove_space_done",
    "pipe2",
    "writeback:sb_clear_inode_writeback_KERN_data",
    "brk",
    "shutdown",
    "getegid32",
    "iowritetime",
    "geteuid32",
]
N_FEATURES = len(FEATURE_ORDER)  # 31

#Will be used for SIEM and the Desktop application
def label_to_name(idx: int):
    return CLASS_NAMES.get(int(idx), f"uknown_{idx}")

def load_csv_to_dataframe(csv_path):
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"No CSV files matched: {csv_path}")
    df = pd.read_csv(csv_path)

    if LABEL_COL not in df.columns:
        raise ValueError(f"Expected a '{LABEL_COL}' column; got {list(df.columns)[:5]}...")
    return df

def prepare_matrix(df):
    feature_names = FEATURE_ORDER
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing {len(missing)} required feature(s): {missing}")
 
    X = df[feature_names].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(0.0)  
    X = X.to_numpy(dtype=np.float32)
    y = df[LABEL_COL].to_numpy().astype(np.int64)
    unknown = sorted(set(np.unique(y).tolist()) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Labels {unknown} fall outside the canonical "
                         f"0..{NUM_CLASSES - 1} range: {CLASS_NAMES}")
 
    return X, y, feature_names

def make_loaders(X, y):
    val_size = 0.15
    test_size = 0.15
    seed = 42
    num_workers = 0
    
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=test_size, 
    stratify=y, random_state=seed)
    val_rel = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=val_rel, 
    stratify=y_tmp, random_state=seed)
    def _loader(Xa, ya, shuffle):
        ds = TensorDataset(torch.from_numpy(Xa), torch.from_numpy(ya))
        return DataLoader(ds, batch_size=256, shuffle=shuffle, 
        num_workers=num_workers, drop_last=False)
    
    return (_loader(X_train, y_train, True),
    _loader(X_val, y_val, False),
    _loader(X_test, y_test, False))

def save_transform(path, feature_names):
    with open(path, 'w') as f:
        json.dump(
            {
                "feature_order": feature_names,
                "class_names": CLASS_NAMES,
                "scalar": None}, f, indent=2)

def main():
    df = load_csv_to_dataframe("../Crowdsensing/merged_df.csv")
    X, y, features = prepare_matrix(df)
    train_loader, val_loader, test_loader = make_loaders(X, y)
    save_transform("transform.json",features)
    n_features = X.shape[1]
    present = sorted(np.unique(y).tolist())
    print(f"records={len(y)} n_features={n_features} n_classes={NUM_CLASSES}")
    print("classes present:", [f"{i}:{CLASS_NAMES[i]}" for i in present])

if __name__ == '__main__':
    main()