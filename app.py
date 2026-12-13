"""Local interactive Streamlit app for handwritten digit recognition."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

from src.preprocessing import canvas_to_mnist

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "mnist_cnn.keras"
METRICS_FILE = ROOT / "reports" / "training_metrics.json"

st.set_page_config(
    page_title="AI Challenge | Handwritten Digits",
    page_icon="✍️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1150px; padding-top: 2rem;}
    .hero {padding: 1.2rem 1.4rem; border-radius: 16px;
           background: linear-gradient(120deg, #102a43, #1d4e89); color: white;}
    .hero h1 {color: white; margin-bottom: .3rem;}
    .hero p {color: #dce8f5; margin-bottom: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>AI Challenge</h1>
      <p>ارسم رقماً من 0 إلى 9، ودع الشبكة العصبية تحاول التعرف عليه.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

if not MODEL_FILE.exists():
    st.warning("لم يتم العثور على النموذج بعد. شغّل train_model.py أولاً لتدريب النموذج وحفظه.")
    st.code("python train_model.py --epochs 5", language="powershell")
    st.stop()


@st.cache_resource
def load_model(model_path: str):
    return tf.keras.models.load_model(model_path)


model = load_model(str(MODEL_FILE))

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.subheader("1. ارسم الرقم")
    st.caption("استخدم الماوس أو شاشة اللمس. ارسم رقماً واحداً بخط واضح.")
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 1)",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key="digit_canvas",
        return_image_data=True,
    )
    predict_clicked = st.button("حلّل الرسم", type="primary", use_container_width=True)
    st.caption("تلميح: اكتب الرقم في منتصف المساحة، وتجنب الخطوط الرفيعة جداً.")

with right:
    st.subheader("2. قراءة النموذج")
    if predict_clicked:
        try:
            input_tensor = canvas_to_mnist(canvas_result.image_data)
            probabilities = model.predict(input_tensor, verbose=0)[0]
            predicted_digit = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_digit])

            st.session_state["last_prediction"] = {
                "digit": predicted_digit,
                "confidence": confidence,
                "probabilities": probabilities.tolist(),
                "processed_image": input_tensor[0, :, :, 0],
            }
        except ValueError as error:
            st.error(str(error))

    result = st.session_state.get("last_prediction")
    if result:
        st.success("اكتمل التحليل")
        metric_col, confidence_col = st.columns(2)
        metric_col.metric("الرقم المتوقع", str(result["digit"]))
        confidence_col.metric("ثقة النموذج", f"{result['confidence']:.1%}")

        probs = np.asarray(result["probabilities"], dtype=float)
        probabilities_df = pd.DataFrame(
            {"الرقم": [str(i) for i in range(10)], "الاحتمال": probs}
        ).sort_values("الاحتمال", ascending=False)
        st.markdown("**احتمالات الأرقام العشرة**")
        st.bar_chart(probabilities_df.set_index("الرقم"), y="الاحتمال")

        with st.expander("عرض الصورة بعد معالجتها إلى 28×28"):
            st.image(result["processed_image"], width=168, clamp=True)
    else:
        st.info("ارسم رقماً ثم اضغط «حلّل الرسم» لعرض التوقع والاحتمالات هنا.")

st.divider()
st.subheader("ماذا تعلم النموذج؟")
col_a, col_b, col_c = st.columns(3)
col_a.metric("عدد الفئات", "10", help="الأرقام من 0 إلى 9")
col_b.metric("صور التدريب", "60,000")
col_c.metric("صور الاختبار", "10,000")

if METRICS_FILE.exists():
    try:
        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        st.caption(
            f"دقة الاختبار أثناء التدريب: {metrics['test_accuracy']:.2%} — "
            f"عدد دورات التدريب المنفذة: {metrics['epochs_completed']}"
        )
    except (KeyError, ValueError, OSError):
        st.caption("ملف إحصائيات التدريب غير مكتمل؛ يمكنك إعادة التدريب لتحديثه.")

st.caption("يعمل هذا التطبيق محلياً على جهازك. بعد تنزيل البيانات وتثبيت المكتبات، لا يحتاج إلى اتصال بالإنترنت.")
