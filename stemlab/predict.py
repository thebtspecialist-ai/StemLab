import os
import joblib
import numpy as np
import sounddevice as sd
from .config import (
    MODEL_DIR, SAMPLE_RATE, CLIP_DURATION,
    CONFIDENCE_THRESHOLD, INSTRUMENT_LABELS
)
from .features import extract_embeddings

_model_cache = None

def _load_model():
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    path = os.path.join(MODEL_DIR, "classifier.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError("No trained model. Run 'python -m stemlab.cli train' first.")
    _model_cache = joblib.load(path)
    return _model_cache

def predict_from_audio(audio: np.ndarray):
    model = _load_model()
    pipeline = model["pipeline"]
    label_map = model["label_map"]

    target_len = int(CLIP_DURATION * SAMPLE_RATE)
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]

    emb = extract_embeddings(audio.reshape(1, -1))
    probs = pipeline.predict_proba(emb)[0]
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])

    idx_to_label = {v: k for k, v in label_map.items()}
    label = idx_to_label[idx]
    all_probs = {idx_to_label[i]: float(p) for i, p in enumerate(probs)}
    return label, confidence, all_probs

def recognize_live(duration: float = CLIP_DURATION, device=None):
    print(f"Listening for {duration}s...")
    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device
    )
    sd.wait()
    audio = audio.flatten()
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.95

    label, confidence, all_probs = predict_from_audio(audio)
    return label, confidence, all_probs

def confirm_if_uncertain(label, confidence, all_probs):
    if confidence >= CONFIDENCE_THRESHOLD:
        print(f"Prediction: {label} (confidence: {confidence:.2%})")
        return label

    print(f"\nLow confidence: {confidence:.2%} for '{label}'")
    print("Top candidates:")
    sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
    for i, (lbl, p) in enumerate(sorted_probs[:3]):
        print(f"  {i+1}. {lbl}: {p:.2%}")
    print("  0. None of these / skip")

    while True:
        choice = input("Enter number to confirm, or 0 to skip: ").strip()
        if choice == "0":
            print("Skipped.")
            return None
        if choice in ("1", "2", "3"):
            idx = int(choice) - 1
            if idx < len(sorted_probs):
                confirmed = sorted_probs[idx][0]
                print(f"Confirmed: {confirmed}")
                return confirmed
        print("Invalid choice. Try again.")