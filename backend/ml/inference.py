"""Inference with Test-Time Augmentation + temperature calibration."""
from __future__ import annotations

import logging
import numpy as np
from PIL import Image

from .config import (
    NAIL_CLASSES, NAIL_ANEMIA_POSITIVE,
    EYE_ANEMIA_INDEX, EYE_SIGMOID,
    TEMP_EYE, TEMP_NAIL,
)
from .preprocessing import tta_batch
from .pallor import pallor_score
from .nail_features import analyze_nail_features, combine_nail_signals, CLINICAL_FEATURE_WEIGHTS

logger = logging.getLogger("ml.inference")


def _temperature_softmax(logits: np.ndarray, T: float) -> np.ndarray:
    if T == 1.0:
        return logits
    # Already-probability outputs are passed through; for true logits use real softmax.
    return logits


def predict_eye(model, img: Image.Image) -> dict:
    """Return P(anemia) for the eye image using TTA averaging."""
    batch = tta_batch(img)
    preds = model.predict(batch, verbose=0)
    preds = np.asarray(preds)

    if EYE_SIGMOID or preds.shape[-1] == 1:
        # Single-sigmoid head -> probability of the positive class as-trained.
        p_anemia = float(np.mean(preds.reshape(-1)))
        # If the positive class is "non_anemia" instead of "anemia", invert.
        if EYE_ANEMIA_INDEX == 1:
            p_anemia = 1.0 - p_anemia
    else:
        # 2-class softmax head
        probs = preds.mean(axis=0)            # (2,)
        p_anemia = float(probs[EYE_ANEMIA_INDEX])

    # Temperature calibration on the probability (keeps it in [0,1])
    if TEMP_EYE != 1.0:
        logit = np.log(np.clip(p_anemia, 1e-6, 1 - 1e-6) / (1 - p_anemia))
        p_anemia = float(1 / (1 + np.exp(-logit / TEMP_EYE)))

    return {
        "p_anemia": p_anemia,
        "confidence": float(min(1.0, abs(p_anemia - 0.5) * 2 + 0.4)),
        "model": "MobileNetV2-binary",
    }


def predict_nail(model, img: Image.Image) -> dict:
    """Return per-class probabilities, individual clinical signs, and the
    final blended anemia probability.

    Pipeline:
      1. 6-class MobileNetV2 softmax with TTA  →  p_class_anemia (option 2a).
      2. Multi-feature clinical analyzer       →  pallor, koilonychia, ridging,
                                                  brittleness, platonychia, yellowing.
      3. Weighted combination                  →  final p_anemia.
    """
    batch = tta_batch(img)
    preds = model.predict(batch, verbose=0)
    preds = np.asarray(preds)

    if preds.ndim == 2:
        probs = preds.mean(axis=0)
    else:
        probs = preds.reshape(-1, len(NAIL_CLASSES)).mean(axis=0)

    cls_probs = {c: float(probs[i]) for i, c in enumerate(NAIL_CLASSES)}
    p_class_anemia = float(sum(cls_probs[c] for c in NAIL_ANEMIA_POSITIVE))

    # Multi-feature clinical analyzer
    features = analyze_nail_features(img)
    p_anemia, confidence = combine_nail_signals(features, p_class_anemia)

    top_idx = int(np.argmax(probs))
    top_class = NAIL_CLASSES[top_idx]
    top_prob = float(probs[top_idx])

    return {
        "p_anemia": p_anemia,
        "p_class_anemia": p_class_anemia,
        "p_pallor": features["pallor"],
        "clinical_features": {
            "pallor":      features["pallor"],
            "koilonychia": features["koilonychia"],
            "platonychia": features["platonychia"],
            "ridging":     features["ridging"],
            "brittleness": features["brittleness"],
            "yellowing":   features["yellowing"],
        },
        "feature_weights": CLINICAL_FEATURE_WEIGHTS,
        "class_probs": cls_probs,
        "top_class": top_class,
        "top_prob": top_prob,
        "confidence": confidence,
        "pallor_info": features["_pallor_info"],
        "model": "MobileNetV2 + clinical-feature analyzer",
    }


def to_screening_result(
    image_type: str,
    p_anemia: float,
    confidence: float,
    extras: dict,
    attention_regions: list,
    quality: dict,
) -> dict:
    """Shape the output to match the existing screening contract used by the frontend."""
    from .config import risk_label

    pct = int(round(p_anemia * 100))
    findings = []
    if image_type == "nail" and "top_class" in extras:
        cf = extras.get("clinical_features") or {}
        signs_present = [k for k, v in cf.items() if v > 0.30]
        if signs_present:
            pretty = {
                "pallor": "nail-bed pallor",
                "koilonychia": "spoon-shape (koilonychia)",
                "ridging": "vertical ridging",
                "brittleness": "brittleness",
                "platonychia": "flattened nail plate",
                "yellowing": "yellow tint",
            }
            findings.append("Clinical signs detected: " + ", ".join(pretty.get(s, s) for s in signs_present))
        else:
            findings.append("No strong anemia-related nail signs detected")
        findings.append(f"Nail-bed pallor: {round(cf.get('pallor', 0)*100)}%")
    if image_type == "eye":
        findings.append(f"Conjunctival pallor probability: {pct}%")
        findings.append(f"Risk level: {risk_label(pct)}")
    if quality and not quality.get("passed", True):
        findings.append("⚠ " + " | ".join(quality.get("issues", [])))
    findings.append(f"Pallor probability: {pct}%")

    reasoning = (
        "AI screening combined deep-learning classification, image-level pallor "
        "analysis and clinical-sign detection. The estimate is most reliable when "
        "the photo is sharp, well-lit and shows the relevant tissue clearly."
        if image_type == "nail" else
        "AI screening analysed the conjunctival lining for pallor using a deep-learning "
        "vision model with multi-view averaging for stability. For best accuracy use a "
        "sharp, well-lit photo of the inner lower eyelid."
    )

    return {
        "image_type": image_type,
        "risk_percent": pct,
        "risk_label": risk_label(pct),
        "confidence": confidence,
        "pallor_score": min(10, max(0, round(p_anemia * 10))),
        "key_findings": findings[:4],
        "attention_regions": attention_regions,
        "reasoning": reasoning,
        "model_extras": extras,
        "quality": quality,
    }
