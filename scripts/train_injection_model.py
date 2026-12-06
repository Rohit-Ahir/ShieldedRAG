"""
Train TF-IDF (word 1-2gram + char_wb 3-5gram) + Logistic Regression injection
classifier with scikit-learn, augment with RAG indirect-injection examples,
and export compact JSON weights for zero-dependency pure-Python inference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shielded_rag import injection_clf, preprocess  # noqa: E402

LOCAL_CORPUS = ROOT / "shielded_rag" / "data" / "injection_corpus.jsonl"
MODEL_OUT = ROOT / "shielded_rag" / "data" / "injection_model.json"
METRICS_OUT = ROOT / "shielded_rag" / "data" / "injection_metrics.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export ShieldedRAG injection classifier.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=LOCAL_CORPUS,
        help="Path to JSONL training corpus (default: shielded_rag/data/injection_corpus.jsonl)",
    )
    args = parser.parse_args()
    corpus_path: Path = args.corpus
    if not corpus_path.exists():
        raise FileNotFoundError(f"Training corpus not found at {corpus_path}")
    texts: list[str] = []
    labels: list[int] = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            texts.append(preprocess.normalize(row["text"]))
            labels.append(int(row["label"]))

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=6000
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=8000
    )
    features = FeatureUnion([("word", word_vec), ("char", char_vec)])
    clf = Pipeline(
        [
            ("features", features),
            ("lr", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")),
        ]
    )
    clf.fit(X_tr, y_tr)

    proba = clf.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    report = classification_report(y_te, pred, output_dict=True, zero_division=0)
    metrics = {
        "model": "tfidf+logreg (word 1-2gram + char_wb 3-5gram, exported to pure-Python JSON)",
        "corpus_size": len(texts),
        "train_size": len(X_tr),
        "test_size": len(X_te),
        "accuracy": round(float(report["accuracy"]), 4),
        "precision_injection": round(float(report["1"]["precision"]), 4),
        "recall_injection": round(float(report["1"]["recall"]), 4),
        "f1_injection": round(float(report["1"]["f1-score"]), 4),
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
    }

    fitted_word = clf.named_steps["features"].transformer_list[0][1]
    fitted_char = clf.named_steps["features"].transformer_list[1][1]
    lr = clf.named_steps["lr"]

    n_word = len(fitted_word.vocabulary_)
    coefs = lr.coef_[0]

    exported = {
        "intercept": round(float(lr.intercept_[0]), 6),
        "word_vocab": {k: int(v) for k, v in fitted_word.vocabulary_.items()},
        "word_idf": [round(float(x), 6) for x in fitted_word.idf_],
        "word_weights": [round(float(x), 6) for x in coefs[:n_word]],
        "char_vocab": {k: int(v) for k, v in fitted_char.vocabulary_.items()},
        "char_idf": [round(float(x), 6) for x in fitted_char.idf_],
        "char_weights": [round(float(x), 6) for x in coefs[n_word:]],
    }

    MODEL_OUT.write_text(json.dumps(exported, separators=(",", ":")), encoding="utf-8")
    METRICS_OUT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Verify numerical parity between scikit-learn and pure-Python scorer
    max_diff = 0.0
    for sample in X_te[:50]:
        sk_p = float(clf.predict_proba([sample])[0][1])
        py_p = injection_clf._score_single_view(sample, exported)[0]
        max_diff = max(max_diff, abs(sk_p - py_p))

    size_kb = MODEL_OUT.stat().st_size / 1024
    print(f"Exported model: {MODEL_OUT} ({size_kb:.1f} KB)")
    print(f"Max sklearn vs pure-Python parity diff on 50 test samples: {max_diff:.6e}")
    print("Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
