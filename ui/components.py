"""Reusable Streamlit pieces for rendering an ImageAnalysis."""
from __future__ import annotations

import streamlit as st

from analysis.image_analysis import ImageAnalysis
from analysis.report import DISCLAIMER, SCORE_NOTE, to_json, to_markdown
from preprocessing.face_detector import draw_boxes
from ui.theme import badge
from ui.visualizations import score_bars


def disclaimer() -> None:
    st.markdown(f'<div class="dg-note"><b>Disclaimer.</b> {DISCLAIMER} Measured accuracy of these models is limited '
                f'and depends heavily on the kind of media; see the Model Performance page before relying on any score.</div>',
                unsafe_allow_html=True)


def render_image_result(a: ImageAnalysis, original_rgb) -> None:
    """Show detection overlay, one block per face, summary metrics and download buttons."""
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Faces found", len(a.faces))
    m2.metric("Image size", f"{a.width}x{a.height}")
    m3.metric("Face detector", a.detector_name.replace("mediapipe-", "MediaPipe ").replace("opencv-", "OpenCV "))
    m4.metric("Total time", f"{a.total_seconds:.2f}s")

    if not a.faces:
        st.warning("No face was detected, so nothing was classified. Try a clearer, front-facing photo "
                   "with the face large enough in the frame.")
        return

    st.image(draw_boxes(original_rgb, [f.face for f in a.faces]), caption="Detected faces (boxes include padding)",
             width="stretch")
    st.caption("Face detection only finds WHERE a face is. It says nothing about whether the face is fake - "
               "that is the classifier's job.")

    for fa in a.faces:
        st.markdown(f"#### Face {fa.face.face_id}")
        left, right = st.columns([1, 2])
        left.image(fa.face.crop, caption=f"Crop {fa.face.box.width}x{fa.face.box.height}px", width="stretch")
        with right:
            for label, s in fa.scores.items():
                st.markdown(f"**{label}** &nbsp; {badge(s.verdict)} &nbsp; <span style='color:#9fb0d0'>"
                            f"raw fake score {s.p_fake:.3f} - model's top label: {s.top_label}</span>",
                            unsafe_allow_html=True)
            if fa.models_disagree:
                st.warning("The two models disagree on this face. Treat the result as unreliable.")
            st.plotly_chart(score_bars({k: v.p_fake for k, v in fa.scores.items()}), width="stretch",
                            key=f"bars_{fa.face.face_id}")

    st.markdown(f'<div class="dg-note">{SCORE_NOTE}</div>', unsafe_allow_html=True)
    st.write("")
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Download report (.md)", to_markdown(a), file_name="deepguard_report.md", mime="text/markdown")
    d2.download_button("Download report (.json)", to_json(a), file_name="deepguard_report.json", mime="application/json")


def render_video_result(a) -> None:
    """Overall assessment, timeline, frame table and downloads for a VideoAnalysis."""
    from analysis.aggregation import NO_FACES
    from analysis.report import VIDEO_NOTE, video_to_json, video_to_markdown
    from analysis.video_analysis import frames_table
    from ui.visualizations import video_timeline

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Frames analysed", f"{a.frames_analysed} / {a.frames_requested}")
    m2.metric("Faces detected", a.faces_detected)
    m3.metric("Video length", f"{a.info.duration_s:.1f}s")
    m4.metric("Processing time", f"{a.total_seconds:.1f}s")
    if a.frames_missing:
        st.warning(f"{a.frames_missing} sampled frame(s) could not be read from this file and were skipped.")

    st.markdown("#### Overall model assessment")
    for label, s in a.summaries.items():
        if s.median is None:
            st.markdown(f"**{label}** &nbsp; {badge(NO_FACES)}", unsafe_allow_html=True)
            continue
        st.markdown(f"**{label}** &nbsp; {badge(s.verdict)} &nbsp; <span style='color:#9fb0d0'>median {s.median:.3f} - "
                    f"mean {s.mean:.3f} - max {s.max:.3f} - {s.share_fake_frames:.0%} of {s.n_frames_with_faces} "
                    f"frames in the fake band</span>", unsafe_allow_html=True)
    verdicts = {s.verdict for s in a.summaries.values()}
    if len(a.summaries) > 1 and len(verdicts) > 1:
        st.warning("The two models disagree on this video. Treat the result as unreliable.")
    if a.faces_detected == 0:
        st.warning("No face was found in any sampled frame, so nothing was classified. Try a clip where a face "
                   "is clearly visible, or sample more frames.")
        return

    series = {label: a.frame_scores(label) for label in a.summaries}
    if any(series.values()):
        st.markdown("#### Suspicious-score timeline")
        st.plotly_chart(video_timeline(series), width="stretch", key="video_timeline")
    st.markdown("#### Frame-by-frame results")
    table = frames_table(a)
    st.dataframe(table, width="stretch", hide_index=True)
    st.markdown(f'<div class="dg-note">{VIDEO_NOTE}</div>', unsafe_allow_html=True)
    st.write("")
    d1, d2, d3, _ = st.columns([1, 1, 1, 1])
    d1.download_button("Report (.md)", video_to_markdown(a), file_name="deepguard_video_report.md", mime="text/markdown")
    d2.download_button("Report (.json)", video_to_json(a), file_name="deepguard_video_report.json", mime="application/json")
    d3.download_button("Frame table (.csv)", table.to_csv(index=False), file_name="deepguard_frames.csv", mime="text/csv")
