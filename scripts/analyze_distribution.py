import json
import os
from collections import Counter

GRAPH_OUT = "data/processed/graphs"
REPORT_FILE = "outputs/reports/class_distribution.md"

def load_labels(split_name, data_type="motion"):
    path = os.path.join(GRAPH_OUT, f"{split_name}_{data_type}_labels.json")
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        return json.load(f)

def generate_report():
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    
    train_labels = load_labels("train", "motion")
    val_labels = load_labels("validation", "motion")
    test_labels = load_labels("test", "motion")
    
    train_counts = Counter(train_labels)
    val_counts = Counter(val_labels)
    test_counts = Counter(test_labels)
    
    train_set = set(train_counts.keys())
    val_set = set(val_counts.keys())
    test_set = set(test_counts.keys())
    
    missing_in_val = val_set - train_set
    missing_in_test = test_set - train_set
    
    all_classes = sorted(list(train_set | val_set | test_set))
    
    report = "# Class Distribution Report (Motion Data)\n\n"
    report += "## Overview\n"
    report += f"- Train Samples: {len(train_labels)} ({len(train_set)} classes)\n"
    report += f"- Val Samples: {len(val_labels)} ({len(val_set)} classes)\n"
    report += f"- Test Samples: {len(test_labels)} ({len(test_set)} classes)\n\n"
    
    report += "## Verification\n"
    if missing_in_val:
        report += f"**WARNING:** The following classes are in Validation but NOT in Train: {', '.join(missing_in_val)}\n"
    else:
        report += "All validation classes exist in the training set.\n"
        
    if missing_in_test:
        report += f"**WARNING:** The following classes are in Test but NOT in Train: {', '.join(missing_in_test)}\n\n"
    else:
        report += "All test classes exist in the training set.\n\n"
        
    report += "## Class Breakdown\n"
    report += "| Class | Train | Val | Test |\n"
    report += "|---|---|---|---|\n"
    
    for cls in all_classes:
        t = train_counts.get(cls, 0)
        v = val_counts.get(cls, 0)
        ts = test_counts.get(cls, 0)
        report += f"| {cls} | {t} | {v} | {ts} |\n"
        
    with open(REPORT_FILE, "w") as f:
        f.write(report)
        
    print(f"Generated distribution report at {REPORT_FILE}")

if __name__ == "__main__":
    generate_report()
