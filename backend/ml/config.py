"""Static configuration for the ML pipeline."""
from pathlib import Path

# Paths
ML_DIR = Path(__file__).parent
MODELS_DIR = ML_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

EYE_MODEL_PATH = MODELS_DIR / "eye_mobilenetv2.h5"
NAIL_MODEL_PATH = MODELS_DIR / "nail_mobilenetv2.h5"
FUSION_META_PATH = MODELS_DIR / "fusion_meta.npz"   # optional sklearn weights

# MobileNetV2 input
IMG_SIZE = 224

# Nail classes (order MUST match the training generator)
NAIL_CLASSES = [
    "acral_lentiginous_melanoma",
    "healthy_nail",
    "onychogryphosis",
    "blue_finger",
    "clubbing",
    "pitting",
]

# 2a mapping: which nail classes count as anemia-positive evidence
NAIL_ANEMIA_POSITIVE = {"blue_finger", "clubbing", "pitting"}

# Eye is binary: index 0 => anemia, index 1 => non-anemia
# (Many Keras ImageDataGenerator setups go alphabetical; "anemia" sorts before
# "non_anemia", so the sigmoid head typically outputs P(anemia).
# We expose EYE_ANEMIA_INDEX in case yours is flipped.)
EYE_ANEMIA_INDEX = 0     # 0 = anemia, 1 = non_anemia (override via env)
EYE_SIGMOID = True       # True if single-sigmoid output; False if 2-class softmax

# Grad-CAM target layer (last conv block in stock MobileNetV2)
GRADCAM_LAYER = "Conv_1"   # alt: "out_relu"

# Confidence calibration (temperature scaling). 1.0 = no calibration.
TEMP_EYE = 1.0
TEMP_NAIL = 1.0

# Quality thresholds
MIN_BLUR_VARIANCE = 60.0   # below = image too blurry
MIN_BRIGHTNESS = 30        # below = too dark (0-255)
MAX_BRIGHTNESS = 230       # above = washed out

# Risk thresholds (anemia probability % -> label)
def risk_label(pct: int) -> str:
    if pct < 35:
        return "Low"
    if pct <= 65:
        return "Moderate"
    return "High"
