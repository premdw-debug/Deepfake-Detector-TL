"""Downloadable reports (Markdown and JSON). Reports contain scores and settings, never image pixels."""
from __future__ import annotations

import json

from analysis.image_analysis import ImageAnalysis
from config.settings import SETTINGS

DISCLAIMER = ("This application provides an AI-based assessment of media authenticity. Its predictions "
              "may be incorrect and should not be treated as definitive proof that media is real or manipulated.")

SCORE_NOTE = ("Scores are raw softmax outputs of pretrained classifiers. They are not calibrated probabilities, "
              "and the Real-looking / Inconclusive / AI-manipulated bands "
              f"(<= {SETTINGS.uncertain_low} / >= {SETTINGS.uncertain_high}) are provisional placeholders "
              "that have not yet been tuned on labelled data.")


def to_dict(a: ImageAnalysis) -> dict:
    return {
        "report_type": "image_analysis",
        "generated": a.created_utc,
        "file": {"name": a.filename, "width_px": a.width, "height_px": a.height},
        "face_detector": a.detector_name,
        "models": [{"label": m.label, "model_id": m.model_id, "revision": m.revision, "device": m.device,
                    "inference_seconds": round(m.seconds, 3)} for m in a.models],
        "bands": {"real_at_or_below": SETTINGS.uncertain_low, "fake_at_or_above": SETTINGS.uncertain_high,
                  "status": "provisional, not tuned on labelled data"},
        "faces": [{
            "face_id": f.face.face_id,
            "box_xyxy": [f.face.box.x1, f.face.box.y1, f.face.box.x2, f.face.box.y2],
            "models_disagree": f.models_disagree,
            "scores": {k: {"p_fake_uncalibrated": round(s.p_fake, 4), "verdict": s.verdict, "top_label": s.top_label}
                       for k, s in f.scores.items()},
        } for f in a.faces],
        "total_seconds": round(a.total_seconds, 3),
        "disclaimer": DISCLAIMER,
        "score_note": SCORE_NOTE,
    }


def to_json(a: ImageAnalysis) -> str:
    return json.dumps(to_dict(a), indent=2)


def to_markdown(a: ImageAnalysis) -> str:
    lines = [
        "# DEEPGUARD AI - Image Analysis Report", "",
        f"- File: {a.filename} ({a.width}x{a.height})",
        f"- Generated: {a.created_utc}",
        f"- Face detector: {a.detector_name}",
        f"- Faces found: {len(a.faces)}",
        f"- Processing time: {a.total_seconds:.2f}s", "",
        "## Models",
    ]
    lines += [f"- {m.label}: `{m.model_id}` @ {(m.revision or 'latest')[:8]} on {m.device}" for m in a.models] or ["- (none run)"]
    lines += ["", "## Faces"]
    if not a.faces:
        lines.append("No face was detected, so no classification was run.")
    for f in a.faces:
        lines.append(f"### Face {f.face.face_id}")
        for label, s in f.scores.items():
            lines.append(f"- {label}: model assessment **{s.verdict}** (raw fake score {s.p_fake:.3f}, uncalibrated)")
        if f.models_disagree:
            lines.append("- Note: the models disagree on this face.")
    lines += ["", "## Important", SCORE_NOTE, "", DISCLAIMER, ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- video reports
VIDEO_NOTE = ("Video-level result = median of each sampled frame's highest face score. Sampled frames are not "
              "independent evidence, faces are not tracked between frames, and a short or noisy clip can mislead.")


def video_to_dict(a) -> dict:
    return {
        "report_type": "video_analysis",
        "generated": a.created_utc,
        "file": {"name": a.filename, "duration_s": round(a.info.duration_s, 2), "fps": round(a.info.fps, 2),
                 "width_px": a.info.width, "height_px": a.info.height},
        "sampling": {"every_n_seconds": a.every_n_seconds, "max_frames": a.max_frames,
                     "frames_requested": a.frames_requested, "frames_analysed": a.frames_analysed,
                     "frames_missing": a.frames_missing},
        "face_detector": a.detector_name,
        "faces_detected_total": a.faces_detected,
        "models": [{"label": m.label, "model_id": m.model_id, "revision": m.revision, "device": m.device,
                    "inference_seconds": round(m.seconds, 3)} for m in a.models],
        "bands": {"real_at_or_below": SETTINGS.uncertain_low, "fake_at_or_above": SETTINGS.uncertain_high,
                  "status": "provisional, not tuned on labelled data"},
        "overall": {k: {"verdict": s.verdict, "method": s.method, "frames_with_faces": s.n_frames_with_faces,
                        "median_score": None if s.median is None else round(s.median, 4),
                        "mean_score": None if s.mean is None else round(s.mean, 4),
                        "max_score": None if s.max is None else round(s.max, 4),
                        "share_of_frames_in_fake_band": None if s.share_fake_frames is None else round(s.share_fake_frames, 3)}
                    for k, s in a.summaries.items()},
        "frames": [{"frame": f.frame_index, "time_s": round(f.timestamp_s, 2), "decoded": f.decoded,
                    "faces": [{"face_id": x.face_id, "scores": {k: {"p_fake_uncalibrated": round(s.p_fake, 4),
                                                                   "verdict": s.verdict} for k, s in x.scores.items()}}
                              for x in f.faces]} for f in a.frames],
        "total_seconds": round(a.total_seconds, 3),
        "disclaimer": DISCLAIMER, "score_note": SCORE_NOTE, "video_note": VIDEO_NOTE,
    }


def video_to_json(a) -> str:
    return json.dumps(video_to_dict(a), indent=2)


def video_to_markdown(a) -> str:
    lines = ["# DEEPGUARD AI - Video Analysis Report", "",
             f"- File: {a.filename} ({a.info.duration_s:.1f}s, {a.info.width}x{a.info.height}, {a.info.fps:.1f} fps)",
             f"- Generated: {a.created_utc}", f"- Face detector: {a.detector_name}",
             f"- Frames analysed: {a.frames_analysed} of {a.frames_requested} sampled "
             f"(every {a.every_n_seconds:g}s, max {a.max_frames})",
             f"- Faces detected (all frames): {a.faces_detected}", f"- Processing time: {a.total_seconds:.2f}s", "",
             "## Overall model assessment"]
    for label, s in a.summaries.items():
        if s.median is None:
            lines.append(f"- {label}: **{s.verdict}**")
        else:
            lines.append(f"- {label}: **{s.verdict}** (median {s.median:.3f}, mean {s.mean:.3f}, max {s.max:.3f}; "
                         f"{s.share_fake_frames:.0%} of {s.n_frames_with_faces} frames in the fake band)")
    lines += ["", "## Models"]
    lines += [f"- {m.label}: `{m.model_id}` @ {(m.revision or 'latest')[:8]} on {m.device}" for m in a.models]
    lines += ["", "## Important", VIDEO_NOTE, "", SCORE_NOTE, "", DISCLAIMER, ""]
    return "\n".join(lines)
