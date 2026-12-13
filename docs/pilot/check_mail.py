"""Пассивная проверка текстовой модели. Читает только локальные JSONL и CSV."""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline


def key(text):
    return " ".join(re.sub(r"\d+", "0", text.casefold()).split())


def report(title, samples):
    texts, labels = zip(*samples)
    score = model.predict_proba(texts)[:, 1]
    pred = score >= 0.5
    p, r, f, _ = precision_recall_fscore_support(labels, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    print(title, len(samples), "TN FP FN TP", tn, fp, fn, tp)
    print("precision recall f1 AP FPR", *(round(v, 4) for v in
          [p, r, f, average_precision_score(labels, score), fp / (tn + fp)]))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    groups = defaultdict(list)
    counts = Counter()
    for part in ["train", "validation", "test"]:
        for line in (root / f"{part}.jsonl").read_text().splitlines():
            item = json.loads(line)
            text, label = item["text"], item["label"]
            counts[label, bool(re.search(r"https?://", text, re.I))] += 1
            groups[key(text)].append((part, text, label))
    print("label and URL", counts)
    clean = defaultdict(list)
    for k, entries in groups.items():
        if k and len({(part, y) for part, _, y in entries}) == 1:
            part, text, y = entries[0]
            clean[part].append((text, y))
    print("retained", {k: len(v) for k, v in clean.items()})
    model = make_pipeline(TfidfVectorizer(min_df=2, max_features=40000, sublinear_tf=True),
                          LogisticRegression(max_iter=500, random_state=42))
    model.fit(*zip(*clean["train"]))
    report("internal", clean["test"])
    labels = {"Safe Email": 0, "Phishing Email": 1}
    with (root / "external.csv").open(encoding="utf-8-sig") as src:
        external = [(r["Email Text"], labels[r["Email Type"]]) for r in csv.DictReader(src)
                    if key(r["Email Text"]) not in groups]
    report("external", external)
