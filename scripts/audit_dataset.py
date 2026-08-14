import json
import os
from collections import Counter, defaultdict


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_FILE = os.path.join(ROOT, "data", "processed", "indexes", "dataset_index.json")
REPORT_FILE = os.path.join(ROOT, "outputs", "reports", "dataset_audit.md")


def _canonical_signer_id(value):
    value = str(value or "unknown")
    return str(int(value)) if value.isdigit() else value


def audit_dataset():
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    if not os.path.exists(INDEX_FILE):
        raise FileNotFoundError("Index not found. Run build_index.py first.")

    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        index = json.load(f)

    sources = Counter(item.get("source", "unknown") for item in index)
    labels = Counter(item.get("label", "unknown") for item in index)
    types = Counter(item.get("type", "unknown") for item in index)
    signer_sources = Counter(item.get("signer_id_source", "unspecified") for item in index)
    review_statuses = Counter(item.get("review_status", "unspecified") for item in index)
    unique_paths = {
        os.path.normcase(os.path.abspath(item.get("filepath", "")))
        for item in index
        if item.get("filepath")
    }

    raw_signers = {
        str(item.get("signer_id"))
        for item in index
        if item.get("signer_id") not in (None, "", "unknown")
    }
    canonical_signers = {_canonical_signer_id(signer) for signer in raw_signers}
    class_signers = defaultdict(set)
    for item in index:
        signer = item.get("signer_id")
        if signer not in (None, "", "unknown"):
            class_signers[item.get("label", "unknown")].add(_canonical_signer_id(signer))

    classes_one_signer = sum(len(class_signers[label]) == 1 for label in labels)
    classes_under_three = sum(len(class_signers[label]) < 3 for label in labels)
    duplicate_rows = len(index) - len(unique_paths)
    authoritative_ids = bool(raw_signers) and signer_sources == Counter({"authoritative": len(index)})
    all_reviewed = review_statuses == Counter({"approved": len(index)})
    signer_independent_split_supported = authoritative_ids and all_reviewed and classes_under_three == 0

    if not index:
        risk_rating = "do_not_use"
    elif signer_independent_split_supported and duplicate_rows == 0:
        risk_rating = "training_candidate_requires_external_validation"
    else:
        risk_rating = "research_only"

    lines = [
        "# Dataset Audit",
        "",
        f"- **Dataset sources:** {dict(sources)}",
        f"- **Index rows / unique paths:** {len(index)} / {len(unique_paths)}",
        f"- **Duplicate path rows:** {duplicate_rows}",
        f"- **Number of classes:** {len(labels)}",
        f"- **Static/dynamic breakdown:** {dict(types)}",
        f"- **Signer-ID sources:** {dict(signer_sources)}",
        f"- **Review statuses:** {dict(review_statuses)}",
        f"- **Raw / canonicalized signer IDs:** {len(raw_signers)} / {len(canonical_signers)}",
        f"- **Classes with one signer:** {classes_one_signer}",
        f"- **Classes with fewer than three signers:** {classes_under_three}",
        f"- **Signer-independent split currently supportable:** {signer_independent_split_supported}",
        f"- **Risk rating:** {risk_rating}",
        "",
        "Filename-derived signer IDs are heuristics, not verified identities. A production claim requires an authoritative manifest, held-out people, genuine external validation, and out-of-vocabulary testing.",
        "",
        "## Class Distribution",
        "",
    ]
    lines.extend(f"- {label}: {count}" for label, count in labels.most_common())
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Audit complete. Report saved to {REPORT_FILE}")
    return {
        "risk_rating": risk_rating,
        "duplicate_rows": duplicate_rows,
        "signer_independent_split_supported": signer_independent_split_supported,
    }


if __name__ == "__main__":
    audit_dataset()
