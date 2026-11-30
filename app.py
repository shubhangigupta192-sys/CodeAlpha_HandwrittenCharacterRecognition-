"""Streamlit front-end: upload or draw a character, get the top-3 predictions."""

from __future__ import annotations

import json

import numpy as np
import streamlit as st

from hwr.config import BEST_CHECKPOINT, METRICS_PATH, MODELS_DIR, PROJECT_ROOT
from hwr.predict import Predictor
from hwr.preprocess import InvalidInputError, decode_data_url

st.set_page_config(
    page_title="Handwritten Alphanumeric Recognition",
    page_icon="✍️",
    layout="wide",
)

INKPAD_DIR = PROJECT_ROOT / "components" / "inkpad"


@st.cache_resource(show_spinner="Loading model…")
def load_predictor(path: str, mtime: float) -> Predictor:
    """Cached per checkpoint file; ``mtime`` busts the cache after retraining."""
    return Predictor(path)


def show_result(result, *, source: str) -> None:
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown(
            f"<div style='font-size:96px;line-height:1.05;font-weight:700;"
            f"font-family:Consolas,monospace'>{result.label}</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Predicted character — confidence {result.confidence * 100:.1f}% ({source})")
    with right:
        st.markdown("**Top 3 predictions**")
        for rank, (char, prob) in enumerate(zip(result.top_chars, result.top_probs), start=1):
            st.write(f"{rank}. **{char}** — {prob * 100:.2f}%")
            st.progress(min(max(float(prob), 0.0), 1.0))
        st.caption("Confidence = softmax probability over the 62 classes.")
    st.markdown("**What the model sees** (28×28, EMNIST-style normalisation)")
    st.image(result.preprocessed.image28, width=140, clamp=True)


def handle_prediction(predictor: Predictor, image, *, source: str) -> None:
    try:
        result = predictor.predict(image, top_k=3)
    except InvalidInputError as exc:
        st.warning(str(exc))
        return
    except Exception as exc:  # noqa: BLE001 - keep the UI alive on unexpected input
        st.error(f"Could not process this image: {exc}")
        return
    show_result(result, source=source)


def sidebar(predictor: Predictor) -> None:
    with st.sidebar:
        st.header("Model")
        st.write(f"Checkpoint: `{predictor.checkpoint_path.name}`")
        meta = predictor.metadata
        if meta.get("epoch") is not None:
            st.write(f"Trained epoch: {meta['epoch']}")
        if meta.get("val_acc") is not None:
            st.write(f"Validation accuracy: {meta['val_acc'] * 100:.2f}%")
        st.caption("Validation split is carved from the official training split.")
        st.divider()
        st.header("Test-set performance")
        if METRICS_PATH.exists():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            st.write(f"Accuracy: **{metrics['accuracy'] * 100:.2f}%**")
            st.write(f"Macro F1: **{metrics['f1_macro']:.4f}**")
            st.write(f"Top-3 accuracy: **{metrics.get('top3_accuracy', float('nan')) * 100:.2f}%**")
            st.caption(f"Measured on {metrics['test_samples']:,} official test images.")
            with st.expander("Per-class detail"):
                st.write(metrics["weakest_classes_by_f1"])
                st.dataframe(metrics["per_class"], height=240)
        else:
            st.info("Run `python -m hwr.evaluate` to generate test metrics.")
        st.divider()
        st.caption("EMNIST ByClass · 62 classes (0-9, A-Z, a-z) · custom CNN, no pretrained weights.")


def main() -> None:
    st.title("Handwritten Alphanumeric Recognition")
    st.caption("62 classes: digits 0–9, uppercase A–Z and lowercase a–z.")

    if not BEST_CHECKPOINT.exists():
        st.error(
            "No trained checkpoint found at "
            f"`{BEST_CHECKPOINT.relative_to(PROJECT_ROOT)}`.\n\n"
            "Train the model first:\n\n```bash\npython -m hwr.train --epochs 8\n```"
        )
        st.stop()

    try:
        predictor = load_predictor(str(BEST_CHECKPOINT), BEST_CHECKPOINT.stat().st_mtime)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the checkpoint: {exc}")
        st.stop()

    sidebar(predictor)

    # A radio (unlike st.tabs) keeps the selected mode across the rerun that a
    # custom component triggers, so the prediction stays visible after drawing.
    mode = st.radio(
        "Input mode",
        ["Upload an image", "Draw a character"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "Upload an image":
        uploaded = st.file_uploader(
            "PNG / JPG image containing a single character",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
        )
        if uploaded is not None:
            raw = uploaded.getvalue()
            st.image(raw, caption=uploaded.name, width=220)
            with st.spinner("Recognising…"):
                handle_prediction(predictor, raw, source=uploaded.name)
    else:
        st.write("Draw one character with the mouse or a touch screen, then press **Recognize**.")
        inkpad = st.components.v1.declare_component("inkpad", path=str(INKPAD_DIR))
        payload = inkpad(key="inkpad", height=390)

        if payload:
            data_url = payload.get("dataUrl") if isinstance(payload, dict) else payload
            if data_url:
                try:
                    image = decode_data_url(str(data_url))
                except InvalidInputError as exc:
                    st.warning(str(exc))
                else:
                    with st.spinner("Recognising…"):
                        handle_prediction(predictor, image, source="drawing")


main()
