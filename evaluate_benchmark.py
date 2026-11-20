"""Analyze Field Testing CSV Benchmark Logs from Android Currency Detector.

Calculates:
- Overall Precision, Recall, Accuracy, and F1-score
- Confusion Matrix (Ground Truth vs Predicted)
- Confidence distribution for Correct vs Incorrect predictions
- Denomination-specific reliability report
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

def analyze_benchmark(csv_path: str = "benchmark_log.csv"):
    if not os.path.exists(csv_path):
        print(f"Error: '{csv_path}' not found!")
        print("Please place the exported benchmark CSV in this directory or pass its path.")
        return

    print("==================================================================")
    print(f"🇮🇳 FIELD BENCHMARK EVALUATION REPORT: {csv_path}")
    print("==================================================================")

    df = pd.read_csv(csv_path)
    if df.empty:
        print("CSV file is empty. No test samples recorded.")
        return

    # Clean data
    df["ground_truth"] = df["ground_truth"].astype(str).str.strip()
    df["predicted"] = df["predicted"].astype(str).str.strip()
    df["is_correct"] = df["is_correct"].astype(str).str.upper().str.strip()

    total_tests = len(df)
    correct_tests = len(df[df["is_correct"] == "YES"])
    accuracy = (correct_tests / total_tests) * 100 if total_tests > 0 else 0

    print(f"Total Test Samples:   {total_tests}")
    print(f"Correct Detections:   {correct_tests}")
    print(f"Incorrect Detections: {total_tests - correct_tests}")
    print(f"Overall Accuracy:     {accuracy:.2f}%\n")

    if "confidence" in df.columns:
        mean_conf_correct = df[df["is_correct"] == "YES"]["confidence"].mean()
        mean_conf_wrong = df[df["is_correct"] == "NO"]["confidence"].mean()
        print(f"Mean Confidence (Correct):   {mean_conf_correct:.3f}" if not np.isnan(mean_conf_correct) else "")
        print(f"Mean Confidence (Incorrect): {mean_conf_wrong:.3f}" if not np.isnan(mean_conf_wrong) else "")
        print()

    # Per-Denomination Breakdown
    denoms = sorted(list(set(df["ground_truth"].unique()).union(set(df["predicted"].unique()))))
    if "none" in denoms:
        denoms.remove("none")

    print("------------------------------------------------------------------")
    print(f"{'Denomination':<15} | {'Tested':<8} | {'Correct':<8} | {'Precision':<10} | {'Recall':<8}")
    print("------------------------------------------------------------------")

    for denom in denoms:
        gt_count = len(df[df["ground_truth"] == denom])
        pred_count = len(df[df["predicted"] == denom])
        tp = len(df[(df["ground_truth"] == denom) & (df["predicted"] == denom)])

        precision = (tp / pred_count * 100) if pred_count > 0 else 0.0
        recall = (tp / gt_count * 100) if gt_count > 0 else 0.0

        print(f"₹{denom:<14} | {gt_count:<8} | {tp:<8} | {precision:>6.1f}%    | {recall:>6.1f}%")

    print("------------------------------------------------------------------\n")

    # Confusion Matrix
    print("------------------------------------------------------------------")
    print("CONFUSION MATRIX (Rows: Actual Ground Truth, Columns: Model Predicted)")
    print("------------------------------------------------------------------")
    ct = pd.crosstab(df["ground_truth"], df["predicted"], margins=True)
    print(ct)
    print("------------------------------------------------------------------\n")

    # Summary Recommendations
    errors = df[df["is_correct"] == "NO"]
    if not errors.empty:
        print("⚠️ Common Confusion Patterns:")
        grouped_errors = errors.groupby(["ground_truth", "predicted"]).size().reset_index(name="count")
        for _, row in grouped_errors.iterrows():
            print(f"   • Actual ₹{row['ground_truth']} misclassified as ₹{row['predicted']} ({row['count']} times)")
        print("\n💡 Recommendation: These specific angle samples can be added into the dataset to fine-tune the model.")
    else:
        print("🎉 Flawless performance! 100% accuracy recorded across all tested angles.")
    print("==================================================================")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "benchmark_log.csv"
    analyze_benchmark(path)
