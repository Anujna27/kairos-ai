"""Conservative, explainable acoustic diagnosis suggestions."""

from __future__ import annotations

from typing import Any


def build_diagnosis(features: dict[str, float], prediction: dict[str, Any]) -> dict[str, Any]:
    """Turn measured acoustic features into a cautious maintenance suggestion."""
    anomaly = bool(prediction.get("is_anomaly")) or prediction.get("status") == "ANOMALY"
    score = float(prediction.get("anomaly_score") or 0.0)
    rms = float(features.get("rms_energy", 0.0))
    centroid = float(features.get("spectral_centroid_hz", 0.0))
    bandwidth = float(features.get("spectral_bandwidth_hz", 0.0))
    if not anomaly:
        return {"detected_sound": "No unusual acoustic pattern detected", "possible_problem": "No immediate acoustic concern", "possible_causes": ["Normal operating variation"], "component": "Not inferable from this recording", "severity": "Low", "recommended_actions": ["Continue routine monitoring", "Keep a baseline recording for comparison"], "next_steps": "Recheck after a change in load, speed, or maintenance state.", "confidence": "Moderate", "disclaimer": "Preliminary audio-based assessment; it is not a certified diagnosis."}
    if centroid > 5000 and bandwidth > 2500:
        sound, problem, component, causes = "Broad high-frequency energy", "Possible friction, rubbing, or bearing wear", "Bearing, shaft, or belt", ["Lubrication issue", "Bearing wear", "Loose or misaligned rotating part"]
    elif rms > 0.35:
        sound, problem, component, causes = "Elevated acoustic energy", "Possible imbalance, looseness, or excessive load", "Motor mount, coupling, or rotating assembly", ["Loose fastener", "Misalignment", "Operating load change"]
    else:
        sound, problem, component, causes = "Unusual machine sound pattern", "A change from the learned healthy baseline", "Not reliably inferable", ["Mechanical wear", "Operating-condition change", "Background noise or recording variation"]
    return {"detected_sound": sound, "possible_problem": problem, "possible_causes": causes, "component": component, "severity": "High" if score > 0.25 else "Medium", "recommended_actions": ["Inspect the suggested component", "Compare with a known healthy recording", "Check vibration, temperature, and operating load"], "next_steps": "Have a qualified technician inspect the machine before making a repair decision.", "confidence": "Low to moderate", "disclaimer": "Preliminary AI-assisted assessment based on acoustic patterns; it is not a certified diagnosis."}
