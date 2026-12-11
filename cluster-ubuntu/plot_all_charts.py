#!/usr/bin/env python3
"""Ve toan bo bieu do matplotlib tu ket qua CSV that cua Buoi 05 (BT08, BT12, BT15, BT18, BT24)."""
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


def save_fig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"Saved chart: {path}")


def main():
    res_dir = sys.argv[1]
    csv_dir = os.path.join(res_dir, "csv")
    shot_dir = os.path.join(res_dir, "screenshots")
    os.makedirs(shot_dir, exist_ok=True)

    # 1. BT18: Bieu do cot so sanh Accuracy cua cac mo hinh (Muc C.3 + LR Z-score + OHE)
    p = os.path.join(csv_dir, "main_models_compare.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        df_plot = df.copy()
        df_plot["AccVal"] = pd.to_numeric(df_plot["Accuracy"], errors="coerce").fillna(0.0)
        fig, ax = plt.subplots(figsize=(10.2, 4.8))
        colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#cccccc"]
        bars = ax.bar(df_plot["Model"], df_plot["AccVal"], color=colors[:len(df_plot)], width=0.58)
        for b, acc, raw in zip(bars, df_plot["AccVal"], df_plot["Accuracy"]):
            if pd.isna(raw) or str(raw).strip() == "":
                ax.text(b.get_x() + b.get_width() / 2, 0.03, "N/A\n(GBT chỉ hỗ trợ\nnhị phân)", ha="center", va="bottom", fontsize=8.5, color="#b22222", fontweight="bold")
            else:
                ax.text(b.get_x() + b.get_width() / 2, acc + 0.015, f"{acc:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, max(0.85, df_plot["AccVal"].max() + 0.12))
        ax.set_title("BT18: So sánh Accuracy giữa các mô hình phân loại trên Amazon Metadata")
        ax.set_xlabel("Mô hình Spark MLlib")
        ax.set_ylabel("Accuracy trên tập test")
        plt.xticks(rotation=12, ha="right")
        save_fig(os.path.join(shot_dir, "bt18_1.png"))

    # 2. BT08: numTrees vs Accuracy & TrainTime
    p = os.path.join(csv_dir, "bt08_numtrees.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        fig, ax1 = plt.subplots(figsize=(8.8, 4.4))
        ax1.plot(df["numTrees"], df["Accuracy"], "-o", color="#2ca02c", linewidth=2.2, label="Accuracy")
        ax1.set_xlabel("Số cây (numTrees)")
        ax1.set_ylabel("Accuracy", color="#2ca02c")
        ax1.set_xticks(df["numTrees"])
        ax2 = ax1.twinx()
        ax2.plot(df["numTrees"], df["TrainTimeSec"], "--s", color="#d62728", linewidth=2.0, label="Thời gian huấn luyện (giây)")
        ax2.set_ylabel("Thời gian huấn luyện (giây)", color="#d62728")
        ax1.set_title("BT08: Ảnh hưởng của numTrees tới Accuracy và thời gian huấn luyện Random Forest")
        save_fig(os.path.join(shot_dir, "bt08_2.png"))

    # 3. BT12: Binary classification (AUC & Accuracy for all 4 models including GBT)
    p = os.path.join(csv_dir, "bt12_binary_models.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        x = range(len(df))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        b1 = ax.bar([i - w/2 for i in x], df["AreaUnderROC"], width=w, label="Area Under ROC (AUC)", color="#1f77b4")
        b2 = ax.bar([i + w/2 for i in x], df["Accuracy"], width=w, label="Accuracy", color="#2ca02c")
        for b in list(b1) + list(b2):
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(list(x))
        ax.set_xticklabels(df["Model"], rotation=10, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title("BT12: So sánh 4 mô hình (gồm GBTClassifier) trên bài toán phân loại nhị phân giá")
        ax.set_ylabel("Điểm đánh giá")
        ax.legend()
        save_fig(os.path.join(shot_dir, "bt12_2.png"))

    # 4. BT15: Local vs Cluster benchmark
    p = os.path.join(csv_dir, "bt15_local_vs_cluster.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        agg = df.groupby("Mode", as_index=False)[["FitSec", "TotalSec"]].mean()
        x = range(len(agg))
        w = 0.32
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        b1 = ax.bar([i - w/2 for i in x], agg["FitSec"], width=w, label="Thời gian fit() trung bình (s)", color="#ff7f0e")
        b2 = ax.bar([i + w/2 for i in x], agg["TotalSec"], width=w, label="Tổng thời gian chạy trung bình (s)", color="#1f77b4")
        for b in list(b1) + list(b2):
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + max(agg["TotalSec"]) * 0.02, f"{v:.2f}s", ha="center", fontsize=9)
        ax.set_xticks(list(x))
        ax.set_xticklabels(agg["Mode"])
        ax.set_title("BT15: So sánh thời gian trung bình (3 lần chạy) Random Forest 50 cây: Local vs Cluster")
        ax.set_ylabel("Thời gian (giây)")
        ax.legend()
        save_fig(os.path.join(shot_dir, "bt15_2.png"))

    # 5. BT24: Repeated 5-seed accuracy mean +/- std
    p = os.path.join(csv_dir, "bt24_repeated_seeds.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(8.8, 4.5))
        ax.errorbar(df["Model"], df["Mean"], yerr=df["Std"], fmt="o", capsize=8, elinewidth=2.2, markersize=8, color="#1f77b4")
        for m, mu, sd in zip(df["Model"], df["Mean"], df["Std"]):
            ax.text(m, mu + sd + 0.008, f"{mu:.4f} ± {sd:.4f}", ha="center", fontsize=9)
        ax.set_title("BT24: Accuracy trung bình ± độ lệch chuẩn qua 5 seed độc lập")
        ax.set_xlabel("Mô hình")
        ax.set_ylabel("Accuracy")
        save_fig(os.path.join(shot_dir, "bt24_2.png"))


if __name__ == "__main__":
    main()
