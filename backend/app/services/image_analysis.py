"""
FreshTrack Image-Based Freshness Analysis Service
Classical computer-vision freshness grader (no training / no GPU required).

Given a produce photo it estimates a Good / Bad quality state by measuring
visual spoilage signatures:
  * Dark spots / bruising      -> low-brightness pixels
  * Brown discoloration / rot  -> brown-hue pixels with reduced brightness
  * Mould / gray patches       -> desaturated, non-highlight pixels
  * Dullness / aging           -> low overall color saturation (vibrancy)
  * Yellowing / chlorosis      -> yellow-hue pixels in green/leafy produce
                                  (the #1 spoilage sign for spinach, lettuce, etc.)

The approach is fully explainable: every deduction is reported back so the
result can be justified during evaluation.
"""

import io
from typing import Dict, Any, Optional
import numpy as np
from PIL import Image, ImageOps

# Commodities where yellowing (chlorosis) is a primary spoilage indicator.
# Matching is substring-based so "green pepper" catches "green peppers", etc.
GREEN_PRODUCE = {
    "spinach", "broccoli", "lettuce", "kale", "cabbage", "cucumber",
    "pea", "peas", "beans", "green pepper", "capsicum", "herb",
    "coriander", "cilantro", "mint", "celery", "zucchini", "okra",
    "chard", "arugula", "parsley", "leafy greens",
}


def _rgb_to_hsv_arrays(arr: np.ndarray):
    """Vectorized RGB->HSV. arr is HxWx3 float in [0,1]. Returns (hue_deg, sat, val)."""
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    diff = mx - mn

    val = mx
    sat = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)

    hue = np.zeros_like(mx)
    safe = diff > 1e-6
    mask_r = safe & (mx == r)
    mask_g = safe & (mx == g) & ~mask_r
    mask_b = safe & (mx == b) & ~mask_r & ~mask_g

    hue[mask_r] = (60.0 * ((g - b)[mask_r] / diff[mask_r])) % 360.0
    hue[mask_g] = 60.0 * ((b - r)[mask_g] / diff[mask_g]) + 120.0
    hue[mask_b] = 60.0 * ((r - g)[mask_b] / diff[mask_b]) + 240.0

    return hue, sat, val


def analyze_image_bytes(data: bytes, fruit: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyzes raw image bytes and returns a structured freshness verdict.
    Never raises on content issues for a valid image; raises ValueError only
    if the bytes are not a decodable image.

    Parameters
    ----------
    data  : raw image bytes (JPEG, PNG, …)
    fruit : optional produce name used to enable yellowing detection for
            green/leafy commodities (e.g. "spinach", "broccoli").
    """
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as e:
        raise ValueError(f"Uploaded file is not a readable image: {e}")

    img = img.resize((256, 256))
    arr = np.asarray(img).astype(np.float32) / 255.0

    hue, sat, val = _rgb_to_hsv_arrays(arr)

    # --- Foreground (produce) mask: drop ONLY pure-white studio background ---
    # (A looser mask than before, so whitish mould stays in the analysis.)
    produce = ~((val > 0.90) & (sat < 0.10))
    produce &= (val > 0.04)
    if produce.sum() < 100:  # fallback if mask removed almost everything
        produce = np.ones_like(val, dtype=bool)

    pv = val[produce]
    ps = sat[produce]
    ph = hue[produce]

    # --- Spoilage signatures (fractions of produce pixels) ---
    healthy_green = (ph >= 70) & (ph <= 170) & (ps > 0.25)                     # natural dark-green produce (broccoli, spinach)
    dark = (pv < 0.33) & ~healthy_green                                        # bruise / rot / black spots (not healthy green)
    # Widened upper hue to 50 so lighter dried brown/tan patches are caught.
    # Brightness cutoff (pv < 0.72) is the primary guard against bright fresh
    # orange/carrot being flagged (they are high-value, not just high-saturation).
    # Sat upper-bound raised to 0.85 to include darker, richly-colored brown rot
    # while still excluding extreme-saturation vivid-orange pixels.
    brown = (ph >= 8) & (ph <= 50) & (ps > 0.15) & (ps < 0.85) & (pv < 0.72)  # brown decay
    mould = (ps < 0.20) & (pv > 0.30) & (pv < 0.82)                            # desaturated gray/white mould patches

    # --- Yellowing / chlorosis detection (leafy-green spoilage signature) ---
    # Yellow hue ~45-68° with moderate saturation/value covers chlorotic leaf
    # tissue that sits between healthy green (hue>=70) and the brown band.
    yellowing = (ph >= 45) & (ph <= 68) & (ps > 0.30) & (pv > 0.35)

    green_ratio = float(healthy_green.mean())                                   # fraction of image that is vibrant green

    # Yellowing counts as spoilage when:
    #   a) the user told us this is a green/leafy commodity, OR
    #   b) we can see meaningful green already (mixed green+yellow = aging leaf)
    # This prevents penalising a naturally all-yellow banana or fresh lemon.
    fruit_l = (fruit or "").strip().lower()
    is_green_produce = any(g in fruit_l for g in GREEN_PRODUCE)
    yellowing_is_spoilage = is_green_produce or (green_ratio > 0.08)

    if yellowing_is_spoilage:
        decay = dark | brown | mould | yellowing
    else:
        decay = dark | brown | mould

    dark_ratio = float(dark.mean())
    brown_ratio = float(brown.mean())
    gray_ratio = float(mould.mean())
    yellow_ratio = float(yellowing.mean())                                      # fraction showing chlorosis/yellowing
    decay_ratio = float(decay.mean())                                           # total spoiled surface fraction
    mean_sat = float(ps.mean())                                                 # overall vibrancy

    # --- Freshness score: dominated by how much of the surface shows decay ---
    score = 100.0
    score -= decay_ratio * 175.0                                              # main driver
    if mean_sat < 0.33:                                                       # dull / aged produce
        score -= (0.33 - mean_sat) * 120.0
    score = float(max(0.0, min(100.0, score)))

    THRESHOLD = 60.0
    is_good = score >= THRESHOLD

    # Confidence = distance from the decision boundary, mapped to 50-99%
    if is_good:
        confidence = 50.0 + (score - THRESHOLD) / (100.0 - THRESHOLD) * 49.0
    else:
        confidence = 50.0 + (THRESHOLD - score) / THRESHOLD * 49.0
    confidence = round(float(max(50.0, min(99.0, confidence))), 1)

    # --- Human-readable diagnosis ---
    factors = []
    if dark_ratio > 0.08:
        factors.append(f"Dark bruise/rot spots detected ({dark_ratio*100:.0f}% of surface)")
    if brown_ratio > 0.08:
        factors.append(f"Brown discoloration present ({brown_ratio*100:.0f}%)")
    if yellowing_is_spoilage and yellow_ratio > 0.08:
        factors.append(
            f"Yellowing/chlorosis detected ({yellow_ratio*100:.0f}% of surface) — leaf aging/spoilage"
        )
    if gray_ratio > 0.10:
        factors.append(f"Mould/gray patches visible ({gray_ratio*100:.0f}%)")
    if mean_sat < 0.35:
        factors.append("Dull, low-vibrancy color (aging)")

    if is_good:
        diagnosis = "Fresh appearance — vibrant color, minimal surface defects."
    else:
        diagnosis = "Spoilage indicators detected: " + (
            "; ".join(factors) if factors else "overall poor visual quality."
        )

    return {
        "success": True,
        "predicted_quality": "Good" if is_good else "Bad",
        "freshness_score": round(score, 1),
        "confidence": confidence,
        "diagnosis": diagnosis,
        "factors": factors,
        "metrics": {
            "dark_spot_ratio": round(dark_ratio, 4),
            "brown_ratio": round(brown_ratio, 4),
            "gray_mould_ratio": round(gray_ratio, 4),
            "yellowing_ratio": round(yellow_ratio, 4),
            "mean_saturation": round(mean_sat, 4),
        },
        "method": "Classical CV freshness grading (HSV color + defect analysis)",
        "disclaimer": (
            "Visual freshness estimate based on surface color and defect analysis. "
            "Does not assess internal quality or ripeness."
        ),
    }
