"""Evaluate a GroupClassifier trained on CodeContests against an
INDEPENDENT out-of-domain test set: HumanEval, using the provisional
LLM-assigned reference labels in data/labels/humaneval_groups.json.

Why this is worth having as its own CLI rather than folding into
cli.train_group_classifier: that CLI's held-out split is still
CodeContests (competitive-programming problem statements); this one asks
a different and more relevant question for the router -- does a
classifier trained on Codeforces-style text generalize to HumanEval-style
text, which is what the router will actually see in the rest of this
pipeline?

This reports accuracy/macro-F1 alongside a MAJORITY-CLASS BASELINE and a
full confusion matrix, specifically so a low accuracy number is
interpretable rather than just alarming: if the classifier scores below
the majority-class baseline, that's a stronger and more specific claim
than "it transferred poorly" -- it means the classifier is actively worse
than guessing the single most common label every time. Read
data/labels/humaneval_groups.json's "_meta" for the labeling methodology
and its single-rater-LLM, not-independently-verified limitation before
treating these as a clean ground truth; we call them "reference labels"
throughout, not "ground truth," for that reason. We have NOT established
that any vocabulary difference between domains is the cause of a low
score here -- label quality, class imbalance, and category-definition
mismatches are equally plausible confounds, and this CLI's output alone
does not distinguish between them.

Usage:
    python -m router.cli.eval_group_classifier_cross_domain \\
        --group-classifier data/cache/group_classifier.joblib
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import confusion_matrix

from router.classification.group_classifier import GroupClassifier
from router.data.groups import ALL_GROUPS
from router.data.benchmarks import load_problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-classifier", default="data/cache/group_classifier.joblib")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--benchmark", default="humaneval", help="humaneval, mbpp, or both: humaneval+mbpp")
    parser.add_argument(
        "--report-out", default="data/cache/group_classifier_cross_domain_report.json"
    )
    args = parser.parse_args()

    clf = GroupClassifier.load(args.group_classifier)
    problems = load_problems(args.benchmark, cache_dir=args.cache_dir, with_groups=True)
    labeled = [p for p in problems if p.tags]
    if len(labeled) < len(problems):
        print(f"WARNING: only {len(labeled)}/{len(problems)} problems have a reference label.")

    texts = [p.prompt for p in labeled]
    true_groups = [p.tags[0] for p in labeled]
    label_counts = Counter(true_groups)
    print(f"Evaluating on {len(labeled)} problems with provisional reference labels.")
    print(f"Reference label distribution: {dict(label_counts)}")

    majority_label, majority_count = label_counts.most_common(1)[0]
    majority_baseline_acc = majority_count / len(labeled)
    print(
        f"Majority-class baseline (always predict {majority_label!r}): "
        f"{majority_baseline_acc:.3f} accuracy"
    )

    result = clf.evaluate(texts, true_groups)
    preds = clf.predict(texts)
    print(f"Predicted label distribution:         {dict(Counter(preds))}")

    print(f"\nOut-of-domain (CodeContests -> HumanEval) classifier accuracy: {result.accuracy:.3f}")
    print(f"  (majority-class baseline was:                                {majority_baseline_acc:.3f})")
    print(f"Out-of-domain macro F1: {result.macro_f1:.3f}")
    print(f"\n{result.report}")

    present_labels = [g for g in ALL_GROUPS if g in set(true_groups) | set(preds)]
    cm = confusion_matrix(true_groups, preds, labels=present_labels)
    print("Confusion matrix (rows=true reference label, cols=predicted):")
    header = "".join(f"{g[:10]:>12s}" for g in present_labels)
    print(f"{'':22s}{header}")
    for label, row in zip(present_labels, cm, strict=True):
        print(f"  true={label:17s}" + "".join(f"{v:12d}" for v in row))

    confusions = [
        {"task_id": p.task_id, "true": t, "pred": pr}
        for p, t, pr in zip(labeled, true_groups, preds, strict=True)
        if t != pr
    ]
    print(f"\n{len(confusions)} misclassified problems (showing up to 10):")
    for c in confusions[:10]:
        print(f"  {c['task_id']:15s} true={c['true']:22s} pred={c['pred']}")

    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(
        json.dumps(
            {
                "n_eval": len(labeled),
                "accuracy": result.accuracy,
                "macro_f1": result.macro_f1,
                "majority_class_baseline_accuracy": majority_baseline_acc,
                "majority_class_label": majority_label,
                "true_label_distribution": dict(label_counts),
                "predicted_label_distribution": dict(Counter(preds)),
                "confusion_matrix_labels": present_labels,
                "confusion_matrix": cm.tolist(),
                "n_misclassified": len(confusions),
                "misclassified": confusions,
            },
            indent=2,
        )
    )
    print(f"\nSaved report to {args.report_out}")


if __name__ == "__main__":
    main()
