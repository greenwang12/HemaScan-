"""Real Grad-CAM implementation using tf.GradientTape.

Returns:
  - heatmap_base64: a PNG overlay (translucent jet colormap) the frontend draws on top.
  - attention_regions: normalized (cx, cy, radius, intensity) hot-spots
    derived from the heatmap so the existing canvas renderer also keeps working.
"""
from __future__ import annotations

import io
import base64
import logging
import numpy as np
from PIL import Image

from .config import IMG_SIZE, GRADCAM_LAYER
from .pallor import tissue_mask

logger = logging.getLogger("ml.gradcam")


def _jet_colormap(values: np.ndarray) -> np.ndarray:
    """Tiny 256-step jet-like colormap implemented inline (no matplotlib runtime cost)."""
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * v - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1.0), 0, 1)
    return np.stack([r, g, b], axis=-1)


def _to_attention_regions(heatmap: np.ndarray, k: int = 3) -> list:
    """Pick top-k hotspot peaks and convert to normalized {cx,cy,radius,intensity}."""
    h, w = heatmap.shape
    flat = heatmap.flatten()
    if flat.max() <= 0:
        return []
    # Simple non-max suppression on a downsampled grid
    grid = 12
    cell_h, cell_w = max(1, h // grid), max(1, w // grid)
    peaks = []
    for i in range(grid):
        for j in range(grid):
            y0, y1 = i * cell_h, min(h, (i + 1) * cell_h)
            x0, x1 = j * cell_w, min(w, (j + 1) * cell_w)
            patch = heatmap[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            v = float(patch.max())
            ly, lx = np.unravel_index(np.argmax(patch), patch.shape)
            peaks.append((v, y0 + ly, x0 + lx))
    peaks.sort(reverse=True)
    chosen = peaks[:k]
    regions = []
    for v, y, x in chosen:
        regions.append({
            "cx": round(x / w, 3),
            "cy": round(y / h, 3),
            "radius": 0.18,
            "intensity": round(min(1.0, v), 3),
        })
    return regions


def gradcam(model, image: Image.Image, class_index: int | None = None,
            layer_name: str | None = None, sigmoid_head: bool = False) -> dict:
    """Compute Grad-CAM for `image` against `model`.

    Args:
        model:        Keras model.
        image:        PIL Image.
        class_index:  Output index to take gradient of (None = top class).
        layer_name:   Last conv layer name. Defaults to config.GRADCAM_LAYER.
        sigmoid_head: True if the head is a single sigmoid (use raw output).
    Returns:
        dict with `heatmap_base64`, `overlay_base64`, `attention_regions`.

    Raises:
        ImportError if TensorFlow is unavailable. Caller (pipeline) should
        handle by falling back to the Gemini vision pipeline.
    """
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError("TensorFlow required for Grad-CAM") from e

    layer_name = layer_name or GRADCAM_LAYER

    def _4d(layer):
        try:
            return len(layer.output.shape) == 4
        except Exception:
            return False

    # 1) Try the requested layer name
    target_layer = None
    try:
        cand = model.get_layer(layer_name)
        if _4d(cand):
            target_layer = cand
    except ValueError:
        pass

    # 2) Try common MobileNetV2 alternatives
    if target_layer is None:
        for alt in ("out_relu", "Conv_1", "Conv_1_bn"):
            try:
                cand = model.get_layer(alt)
                if _4d(cand):
                    target_layer = cand
                    break
            except ValueError:
                continue

    # 3) Some models wrap MobileNetV2 as a NESTED Functional submodel.
    #    Look inside any top-level Functional/Model layer.
    if target_layer is None:
        for layer in model.layers:
            inner = getattr(layer, "layers", None)
            if not inner:
                continue
            # Search inside the submodel for the last 4D layer
            inner_target = None
            for sub in inner:
                if _4d(sub):
                    inner_target = sub
            if inner_target is not None:
                # The Functional layer itself IS a feature-map output we can use
                if _4d(layer):
                    target_layer = layer
                else:
                    target_layer = inner_target
                break

    # 4) Last resort: scan top-level for any 4D output
    if target_layer is None:
        for layer in reversed(model.layers):
            if _4d(layer):
                target_layer = layer
                break

    if target_layer is None:
        raise RuntimeError("No 4-D conv layer found for Grad-CAM.")

    # Build a sub-graph that exposes the target feature map + final prediction.
    # Strategy: prefer the Functional API rebuild (works for models with skip
    # connections like inlined MobileNetV2); fall back to a linear walk
    # (works for Sequential wrappers like the eye model).
    grad_model = None
    try:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output],
        )
    except Exception:
        grad_model = None
    if grad_model is None:
        sub_input = tf.keras.Input(shape=model.input_shape[1:])
        x = sub_input
        conv_out_symbolic = None
        for layer in model.layers:
            x = layer(x)
            if layer is target_layer:
                conv_out_symbolic = x
        final_out_symbolic = x
        grad_model = tf.keras.Model(inputs=sub_input, outputs=[conv_out_symbolic, final_out_symbolic])

    # Prepare input
    img_resized = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = (np.asarray(img_resized, dtype=np.float32) / 127.5) - 1.0
    arr = np.expand_dims(arr, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(arr, training=False)
        if sigmoid_head or predictions.shape[-1] == 1:
            target = predictions[:, 0]
        else:
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))
            target = predictions[:, class_index]

    grads = tape.gradient(target, conv_outputs)               # (1, h, w, c)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()    # (c,)
    fmap = conv_outputs[0].numpy()                            # (h, w, c)
    cam = np.einsum("hwc,c->hw", fmap, pooled)
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / (cam.max() + 1e-8)

    # Upscale heatmap to IMG_SIZE
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    cam_np = np.asarray(cam_img, dtype=np.float32) / 255.0

    # Tissue-mask gate: bias the heatmap toward flesh-toned regions
    # (conjunctiva / nail-bed) so it doesn't waste attention on iris, pupil,
    # background, shadows. We keep 50% of the raw signal so the model's voice
    # is preserved even where the tissue mask is uncertain.
    try:
        mask = tissue_mask(img_resized, size=(IMG_SIZE, IMG_SIZE))
        gated = cam_np * (0.50 + 0.50 * mask)
        # Gamma boost to lift mid-range hot regions into the visible range
        gated = np.power(np.clip(gated, 0.0, 1.0), 0.65)
        if gated.max() > 0:
            gated = gated / (gated.max() + 1e-8)
        cam_np = gated
    except Exception:
        # If anything fails in the mask, fall back to raw Grad-CAM
        pass

    # Build colored overlay — stronger saturation + higher base alpha so
    # the heatmap is visually clear on top of the original image.
    rgb = (_jet_colormap(cam_np) * 255).astype(np.uint8)
    alpha = (np.clip(cam_np * 1.35, 0.0, 1.0) * 235).astype(np.uint8)
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    overlay = Image.fromarray(rgba, mode="RGBA")

    # Composite overlay onto the original image for an "overlay_base64"
    base = img_resized.convert("RGBA")
    composed = Image.alpha_composite(base, overlay).convert("RGB")

    def to_b64(img: Image.Image, fmt="PNG") -> str:
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "heatmap_base64": to_b64(overlay, fmt="PNG"),   # translucent overlay (RGBA)
        "overlay_base64": to_b64(composed, fmt="JPEG"), # original + heatmap composited
        "attention_regions": _to_attention_regions(cam_np, k=3),
        "layer": target_layer.name,
    }
