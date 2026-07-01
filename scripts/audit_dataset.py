import os
import json
from collections import Counter

INDEX_FILE = "data/processed/indexes/dataset_index.json"
REPORT_FILE = "outputs/reports/dataset_audit.md"

def audit_dataset():
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    
    if not os.path.exists(INDEX_FILE):
        print("Index not found. Run build_index.py first.")
        return
        
    with open(INDEX_FILE, "r") as f:
        index = json.load(f)
        
    total_samples = len(index)
    sources = Counter([x['source'] for x in index])
    labels = Counter([x['label'] for x in index])
    types = Counter([x['type'] for x in index])
    signers = Counter([x['signer_id'] for x in index])
    
    num_classes = len(labels)
    has_signers = any(s != "unknown" for s in signers.keys())
    
    if total_samples == 0:
        risk_rating = "do_not_use"
    elif not has_signers:
        risk_rating = "prototype_only"
    else:
        risk_rating = "safe_for_training"
        
    report = f"""# Dataset Audit

- **Dataset sources:** {dict(sources)}
- **Number of samples:** {total_samples}
- **Number of classes:** {num_classes}
- **Static/dynamic breakdown:** {dict(types)}
- **Whether signer IDs exist:** {has_signers}
- **Whether signer-independent split is possible:** {has_signers}
- **Risk rating:** {risk_rating}

## Class Distribution
"""
    for label, count in labels.most_common(20):
        report += f"- {label}: {count}\n"
        
    with open(REPORT_FILE, "w") as f:
        f.write(report)
        
    print(f"Audit complete. Report saved to {REPORT_FILE}")

if __name__ == "__main__":
    audit_dataset()
