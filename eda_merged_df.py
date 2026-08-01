#Note: I will just continue with 31 feature (br_mis_pred is missing)
import json
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt 
import os
#Use this counts from Table 4 in the paper to map label 
#The list is from Dataset Github repo, in py_dataset/sys_func.py

labels = [
        "normal",
        "ransomware",
        "thetick",
        "bashlite",
        "httpbackdoor",
        "beurk",
        "backdoor",
        "bdvl",
        "xmrig",
    ]


def strip_columns(df):
    df.columns = df.columns.str.strip().str.replace(r"^[^:]+:", 
    "", regex=True)
    return df


def plot_class_distribution(df, names, out):
    counts = df["label"].value_counts().sort_index()
    labels = [names[int(i)] for i in counts.index]
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, counts.values, color='#3b6ea5')
    ax.set_title("Class / Label Distribution")
    ax.set_ylabel("Number of records")
    ax.bar_label(bars, fmt="%d", fontsize=8, padding=2)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(out, "01_class_distribution.png"), dpi=120)
    plt.close(fig)
    pct = (counts / counts.sum() * 100).round(2)
    imbalance = counts.max() / counts.min()
    lines = ["=== Class Distribution ==="]
    for i, c in counts.items():
        lines.append(f" {names[int(i)]:<16} {c:>7} ({pct[i]:>5}%)")
    lines.append(f" imbalance ratio (max/min): {imbalance:.2f}")


def plot_histogram(df, features, out):
    
    number_of_features = len(features)
    cols = 4
    rows = int(np.ceil(number_of_features / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.4))
    axes = axes.ravel()
    for ax, f in zip(axes, features):
        ax.hist(df[f].dropna(), bins=50, color="#5a8f69")
        ax.set_title(f, fontsize=7)
        ax.tick_params(labelsize=6)
    
    for ax in axes[number_of_features:]:
        ax.axis("off")
    fig.suptitle("Per-feature Histograms", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(os.path.join(out, "02_histograms.png"), dpi=110)
    plt.close(fig)
    
def plot_skewbess(df, features, out):
    skew = df[features].skew().sort_values()
    fig, ax = plt.subplots(figsize=(9, 9))
    colors = ["#c0504d" if abs(v) > 1 else "#4f81bd" for v in skew.values]
    ax.barh(skew.index, skew.values, color=colors)
    ax.axvline(1, ls="--", c="grey", lw=0.8)
    ax.axvline(-1, ls="--", c="grey", lw=0.8)
    ax.set_title("Feature Skewness  (|skew| > 1 flagged red)")
    ax.set_xlabel("skewness")
    ax.tick_params(labelsize=7)
    plt.tight_layout()
    fig.savefig(os.path.join(out, "03_skewness.png"), dpi=120)
    plt.close(fig)


def plot_features_correlations(df, features, out, threshold=0.95):
    corr = df[features].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=90, fontsize=6)
    ax.set_yticklabels(features, fontsize=6)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    fig.savefig(os.path.join(out, "04_correlation.png"), dpi=120)
    plt.close(fig)

def plot_eda(df, features, out):
    plot_class_distribution(df, labels, out)
    plot_histogram(df, features, out)
    plot_skewbess(df, features, out)
    plot_features_correlations(df, features, out)

def main():
    dataset = "../Crowdsensing/merged_df.csv"
    df = pd.read_csv(dataset)
    df = strip_columns(df)
    out = "eda_out"
    features = df.columns.array[:-1] #Drop label
    plot_eda(df, features, out)
    
   

if __name__ == '__main__':
    main()