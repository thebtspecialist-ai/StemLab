import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from .dataset import load_all_samples, label_to_index
from .features import extract_embeddings
from .config import MODEL_DIR, INSTRUMENT_LABELS

def train_classifier():
    print("Loading samples...")
    audios, labels, paths = load_all_samples()
    print(f"Loaded {len(audios)} samples across {len(set(labels))} classes.")

    from collections import Counter
    counts = Counter(labels)
    for label in INSTRUMENT_LABELS:
        print(f"  {label}: {counts.get(label, 0)} samples")
    if len(counts) < 2:
        raise RuntimeError("Need at least 2 instrument classes with samples to train.")

    print("Extracting PANNs embeddings (this may take a while on CPU)...")
    embeddings = extract_embeddings(audios)
    print(f"Embeddings shape: {embeddings.shape}")

    label_map = label_to_index(INSTRUMENT_LABELS)
    y = np.array([label_map[l] for l in labels])

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=2000,
            C=1.0,
            multi_class="multinomial",
            solver="lbfgs"
        ))
    ])

    min_count = min(counts.values())
    if min_count >= 5:
        n_splits = min(5, min_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_val_score(clf, embeddings, y, cv=cv, scoring="accuracy")
        print(f"Cross-validation accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")
    else:
        print("Too few samples per class for cross-validation; skipping.")

    clf.fit(embeddings, y)
    model_path = os.path.join(MODEL_DIR, "classifier.joblib")
    joblib.dump({"pipeline": clf, "label_map": label_map}, model_path)
    print(f"Model saved: {model_path}")
    return model_path