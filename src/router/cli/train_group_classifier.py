"""Train and evaluate the task-group classifier (proposal Step 1) on
CodeContests' (description, cf_tags) pairs.

Usage:
    python -m router.cli.train_group_classifier \\
        --cache-dir data/raw --model-out data/cache/group_classifier.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from CMSC848N_final_project.src.router.classification.group_classifier import GroupClassifier
from CMSC848N_final_project.src.router.data.code_contests import load_code_contests_groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="data/raw")
    parser.add_argument("--model-out", default="data/cache/group_classifier.joblib")
    parser.add_argument("--report-out", default="data/cache/group_classifier_report.json")
    parser.add_argument("--min-group-count", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    examples = load_code_contests_groups(
        cache_dir=args.cache_dir, min_group_count=args.min_group_count
    )
    texts = [e.text for e in examples]
    labels = [e.group for e in examples]
    print(f"Loaded {len(examples)} tagged problems.")

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=args.test_size, random_state=args.seed, stratify=labels
    )

    clf = GroupClassifier().fit(train_texts, train_labels)
    result = clf.evaluate(test_texts, test_labels)

    print(f"\nHeld-out accuracy: {result.accuracy:.3f}")
    print(f"Held-out macro F1:  {result.macro_f1:.3f}")
    print(f"\n{result.report}")

    clf.save(args.model_out)
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(
        json.dumps(
            {
                "n_train": len(train_texts),
                "n_test": len(test_texts),
                "accuracy": result.accuracy,
                "macro_f1": result.macro_f1,
            },
            indent=2,
        )
    )
    print(f"\nSaved model to {args.model_out}, report to {args.report_out}")


if __name__ == "__main__":
    main()
