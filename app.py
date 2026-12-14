
from __future__ import annotations

import io
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageOps, UnidentifiedImageError
from streamlit_drawable_canvas import st_canvas

from src.preprocessing import canvas_to_mnist


# =====================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent

MNIST_MODEL_FILE = ROOT / "models" / "mnist_cnn.keras"
MNIST_METRICS_FILE = ROOT / "reports" / "training_metrics.json"

INDUSTRIAL_MODEL_FILE = (
    ROOT / "models" / "neu_surface_defects_v2_deploy.keras"
)

INDUSTRIAL_METRICS_FILE = (
    ROOT / "reports" / "neu_training_metrics_v2.json"
)

INDUSTRIAL_IMAGE_SIZE = (128, 128)

# IMPORTANT:
# This order must remain identical to the training order.

INDUSTRIAL_CLASSES = [
    {
        "code": "CR",
        "english": "Crazing",
        "arabic": "تشققات السطح"
    },
    {
        "code": "IN",
        "english": "Inclusion",
        "arabic": "الشوائب"
    },
    {
        "code": "PA",
        "english": "Patches",
        "arabic": "البقع"
    },
    {
        "code": "PS",
        "english": "Pitted Surface",
        "arabic": "الأسطح المنقّرة"
    },
    {
        "code": "RS",
        "english": "Rolled-in Scale",
        "arabic": "قشور الدرفلة"
    },
    {
        "code": "SC",
        "english": "Scratches",
        "arabic": "الخدوش"
    }
]


# =====================================================
# MEDICAL BRAIN MRI MODEL CONFIGURATION
# =====================================================

MEDICAL_MODEL_FILE = (
    ROOT / "models" / "brain_mri_mobilenetv2_v2.keras"
)

MEDICAL_METRICS_FILE = (
    ROOT / "reports" / "brain_mri_metrics_v2.json"
)

MEDICAL_IMAGE_SIZE = (160, 160)

# This order must exactly match CLASS_NAMES in the training script.
MEDICAL_CLASSES = [
    {
        "code": "glioma",
        "english": "Glioma",
        "arabic": "ورم دبقي"
    },
    {
        "code": "meningioma",
        "english": "Meningioma",
        "arabic": "ورم سحائي"
    },
    {
        "code": "notumor",
        "english": "No Tumor (dataset label)",
        "arabic": "لا يوجد وسم ورم في بيانات المجموعة"
    },
    {
        "code": "pituitary",
        "english": "Pituitary",
        "arabic": "ورم الغدة النخامية"
    }
]


# =====================================================
# 2. STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Challenge | AI Laboratory",
    page_icon="🔬",
    layout="wide"
)


st.markdown(
    """
    <style>
    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 1.5rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #102a43, #1d4e89);
        color: white;
        margin-bottom: 1rem;
    }

    .hero h1 {
        color: white;
        margin-bottom: .3rem;
    }

    .hero p {
        color: #dce8f5;
        margin-bottom: 0;
    }

    .section-note {
        padding: 12px;
        border-radius: 10px;
        background: rgba(128, 128, 128, 0.10);
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.markdown(
    """
    <div class="hero">
        <h1>AI Challenge</h1>
        <p>
            اكتشف كيف تتعلم الشبكات العصبية تحليل الصور
            والتعرف على الأنماط واستخراج المعلومات منها.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 3. MODEL LOADING
# =====================================================

@st.cache_resource
def load_model(model_path: str):
    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def read_metrics(path: Path):

    if not path.exists():
        return None

    try:
        return json.loads(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None


def preprocess_steel_image(image: Image.Image):

    """
    Must match the preprocessing used during V2 training:
    grayscale -> 128x128 -> float32 -> divide by 255.
    """

    image = image.convert("L")

    image = image.resize(
        INDUSTRIAL_IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    input_tensor = image_array[np.newaxis, :, :, np.newaxis]

    return input_tensor, image_array


def preprocess_brain_mri_image(image: Image.Image):
    """Match V2 training: grayscale source, RGB input, 160x160, 0..255.

    MobileNetV2 rescaling is already part of the saved model.
    Do not divide these pixel values by 255 here.
    """
    image = image.convert("L")
    image = image.resize(
        MEDICAL_IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )
    image = image.convert("RGB")
    image_array = np.asarray(image, dtype=np.float32)
    input_tensor = np.expand_dims(image_array, axis=0)
    return input_tensor, image


# =====================================================
# 5. EXPERIMENT TABS
# =====================================================

digit_tab, industrial_tab, medical_tab = st.tabs([
    "🔢 التعرف على الأرقام",
    "🏭 فحص عيوب الفولاذ",
    "🧠 تحليل صور MRI"
])


# =====================================================
# TAB 1 - MNIST DIGIT RECOGNITION
# =====================================================

with digit_tab:

    st.header("Digit Recognition")

    st.caption(
        "ارسم رقماً من 0 إلى 9 وشاهد كيف تتعرف عليه الشبكة العصبية."
    )

    if not MNIST_MODEL_FILE.exists():

        st.warning(
            "لم يتم العثور على نموذج الأرقام القديم. "
            "تأكد من وجود models/mnist_cnn.keras."
        )

    else:

        mnist_model = load_model(
            str(MNIST_MODEL_FILE)
        )

        left, right = st.columns(
            [1, 1.15],
            gap="large"
        )

        with left:

            st.subheader("1. ارسم الرقم")

            st.caption(
                "استخدم الماوس أو شاشة اللمس لرسم رقم واحد بوضوح."
            )

            canvas_result = st_canvas(

                fill_color="rgba(0, 0, 0, 1)",

                stroke_width=18,

                stroke_color="#FFFFFF",

                background_color="#000000",

                width=280,

                height=280,

                drawing_mode="freedraw",

                key="digit_canvas_v2",

                return_image_data=True
            )

            predict_clicked = st.button(
                "حلّل الرسم",
                type="primary",
                use_container_width=True,
                key="digit_predict_button"
            )

        with right:

            st.subheader("2. نتيجة التحليل")

            if predict_clicked:

                try:

                    input_tensor = canvas_to_mnist(
                        canvas_result.image_data
                    )

                    probabilities = mnist_model.predict(
                        input_tensor,
                        verbose=0
                    )[0]

                    predicted_digit = int(
                        np.argmax(probabilities)
                    )

                    confidence = float(
                        probabilities[predicted_digit]
                    )

                    st.session_state["last_digit_prediction"] = {
                        "digit": predicted_digit,
                        "confidence": confidence,
                        "probabilities": probabilities.tolist(),
                        "processed_image": input_tensor[0, :, :, 0]
                    }

                except ValueError as error:

                    st.error(str(error))

            result = st.session_state.get(
                "last_digit_prediction"
            )

            if result:

                st.success("اكتمل التحليل")

                metric_col, confidence_col = st.columns(2)

                metric_col.metric(
                    "الرقم المتوقع",
                    str(result["digit"])
                )

                confidence_col.metric(
                    "أعلى احتمال",
                    f"{result['confidence']:.1%}"
                )

                probs = np.asarray(
                    result["probabilities"]
                )

                digit_df = pd.DataFrame({
                    "الرقم": [str(i) for i in range(10)],
                    "الاحتمال": probs
                })

                st.markdown("**احتمالات الأرقام**")

                st.bar_chart(
                    digit_df.set_index("الرقم"),
                    y="الاحتمال"
                )

                with st.expander(
                    "عرض الصورة بعد المعالجة"
                ):

                    st.image(
                        result["processed_image"],
                        width=168,
                        clamp=True
                    )

            else:

                st.info(
                    "ارسم رقماً ثم اضغط على زر تحليل الرسم."
                )

        st.divider()

        st.subheader("معلومات النموذج")

        col_a, col_b, col_c = st.columns(3)

        col_a.metric("عدد الفئات", "10")
        col_b.metric("صور التدريب", "60,000")
        col_c.metric("صور الاختبار", "10,000")

        mnist_metrics = read_metrics(
            MNIST_METRICS_FILE
        )

        if mnist_metrics:

            st.caption(
                "دقة الاختبار أثناء التدريب: "
                f"{mnist_metrics.get('test_accuracy', 0):.2%}"
            )


# =====================================================
# TAB 2 - INDUSTRIAL AI INSPECTOR
# =====================================================

with industrial_tab:

    st.header("Industrial AI Inspector")

    st.caption(
        "نموذج ذكاء اصطناعي لتحليل صور أسطح الفولاذ "
        "والتعرف على أنواع العيوب الصناعية."
    )

    st.markdown(
        """
        <div class="section-note">
            ارفع صورة مقربة لسطح فولاذ، وسيحاول النموذج
            تحديد نوع العيب من بين ست فئات تعلمها أثناء التدريب.
        </div>
        """,
        unsafe_allow_html=True
    )

    if not INDUSTRIAL_MODEL_FILE.exists():

        st.error(
            "لم يتم العثور على النموذج الصناعي."
        )

        st.code(
            "models/neu_surface_defects_v2.keras"
        )

    else:

        industrial_model = load_model(
            str(INDUSTRIAL_MODEL_FILE)
        )

        upload_col, result_col = st.columns(
            [1, 1.15],
            gap="large"
        )

        with upload_col:

            st.subheader("1. ارفع صورة المنتج")

            uploaded_file = st.file_uploader(
                "اختر صورة لسطح الفولاذ",
                type=["png", "jpg", "jpeg", "bmp"],
                key="steel_image_upload",
                help=(
                    "استخدم صورة مقربة وواضحة لسطح الفولاذ، "
                    "ويفضّل أن تكون مشابهة لصور بيانات التدريب."
                )
            )

            preview_image = None
            file_hash = None

            if uploaded_file is not None:

                file_bytes = uploaded_file.getvalue()

                file_hash = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                if (
                    st.session_state.get("industrial_file_hash")
                    != file_hash
                ):

                    st.session_state.pop(
                        "industrial_prediction",
                        None
                    )

                    st.session_state["industrial_file_hash"] = (
                        file_hash
                    )

                try:

                    with Image.open(
                        io.BytesIO(file_bytes)
                    ) as source_image:

                        preview_image = ImageOps.exif_transpose(
                            source_image
                        ).convert("RGB")

                    st.image(
                        preview_image,
                        caption="الصورة التي اخترتها",
                        use_container_width=True
                    )

                except (
                    UnidentifiedImageError,
                    OSError
                ):

                    st.error(
                        "تعذرت قراءة الصورة. "
                        "اختر ملف صورة صالحاً."
                    )

                    preview_image = None

            else:

                st.info(
                    "ارفع صورة حتى تتمكن من بدء التحليل."
                )

        with result_col:

            st.subheader("2. تحليل الصورة")

            if preview_image is not None:

                analyze_clicked = st.button(
                    "🔍 تحليل الصورة واكتشاف العيب",
                    type="primary",
                    use_container_width=True,
                    key="industrial_analyze_button"
                )

                if analyze_clicked:

                    try:

                        with st.spinner(
                            "يقوم النموذج بتحليل الصورة..."
                        ):

                            input_tensor, processed_image = (
                                preprocess_steel_image(
                                    preview_image
                                )
                            )

                            probabilities = (
                                industrial_model.predict(
                                    input_tensor,
                                    verbose=0
                                )[0]
                            )

                            if (
                                len(probabilities) != 6
                                or not np.isfinite(probabilities).all()
                            ):

                                raise ValueError(
                                    "النموذج أعاد نتائج غير صالحة."
                                )

                            predicted_index = int(
                                np.argmax(probabilities)
                            )

                            predicted_class = (
                                INDUSTRIAL_CLASSES[
                                    predicted_index
                                ]
                            )

                            st.session_state[
                                "industrial_prediction"
                            ] = {

                                "file_hash": file_hash,

                                "predicted_code": (
                                    predicted_class["code"]
                                ),

                                "predicted_english": (
                                    predicted_class["english"]
                                ),

                                "predicted_arabic": (
                                    predicted_class["arabic"]
                                ),

                                "probability": float(
                                    probabilities[predicted_index]
                                ),

                                "probabilities": (
                                    probabilities.tolist()
                                ),

                                "processed_image": processed_image
                            }

                    except (
                        ValueError,
                        OSError,
                        tf.errors.OpError
                    ) as error:

                        st.error(
                            f"تعذّر تحليل الصورة: {error}"
                        )

                result = st.session_state.get(
                    "industrial_prediction"
                )

                if (
                    result is not None
                    and result.get("file_hash") == file_hash
                ):

                    st.success("اكتمل تحليل الصورة")

                    st.markdown("### نتيجة التصنيف")

                    metric_col, probability_col = st.columns(2)

                    metric_col.metric(
                        "العيب المتوقع",
                        result["predicted_arabic"]
                    )

                    probability_col.metric(
                        "أعلى احتمال للنموذج",
                        f"{result['probability']:.2%}"
                    )

                    st.caption(
                        f"التصنيف باللغة الإنجليزية: "
                        f"{result['predicted_english']} "
                        f"({result['predicted_code']})"
                    )

                    # Display all six probabilities

                    probability_df = pd.DataFrame({

                        "نوع العيب": [
                            item["arabic"]
                            for item in INDUSTRIAL_CLASSES
                        ],

                        "احتمال النموذج": (
                            result["probabilities"]
                        )
                    })

                    probability_df = probability_df.sort_values(
                        "احتمال النموذج",
                        ascending=False
                    )

                    st.markdown(
                        "**مقارنة احتمالات الفئات الست**"
                    )

                    st.bar_chart(
                        probability_df.set_index("نوع العيب"),
                        y="احتمال النموذج"
                    )

                    with st.expander(
                        "عرض الصورة بعد المعالجة"
                    ):

                        st.image(
                            result["processed_image"],
                            caption="الصورة الرمادية بعد تغيير حجمها إلى 128×128",
                            width=260,
                            clamp=True
                        )

            else:

                st.info(
                    "بعد رفع صورة صالحة، اضغط على زر التحليل "
                    "لعرض النتيجة هنا."
                )

        st.divider()

        st.subheader("معلومات النموذج الصناعي")

        industrial_metrics = read_metrics(
            INDUSTRIAL_METRICS_FILE
        )

        if industrial_metrics:

            metric_a, metric_b, metric_c = st.columns(3)

            metric_a.metric(
                "دقة الاختبار",
                f"{industrial_metrics['test_accuracy']:.2%}"
            )

            metric_b.metric(
                "صور التدريب",
                f"{industrial_metrics['split']['training']:,}"
            )

            metric_c.metric(
                "صور الاختبار",
                f"{industrial_metrics['split']['testing']:,}"
            )

            st.caption(
                "هذه الدقة مقاسة على مجموعة اختبار NEU-CLS، "
                "ولا تمثل ضماناً للدقة في بيئة مصنع حقيقية."
            )

        st.markdown(
            """
            **الفئات التي تعلم النموذج التعرف عليها:**

            - Crazing: تشققات السطح.
            - Inclusion: الشوائب.
            - Patches: البقع.
            - Pitted Surface: الأسطح المنقّرة.
            - Rolled-in Scale: قشور الدرفلة.
            - Scratches: الخدوش.
            """
        )

        st.warning(
            "هذا نموذج تجريبي مدرّب على صور أسطح الفولاذ "
            "من مجموعة NEU-CLS. لا يُعد نظام فحص صناعي معتمداً، "
            "وقد تكون نتائجه غير موثوقة للصور المختلفة عن بيانات تدريبه."
        )


# =====================================================
# TAB 3 - BRAIN MRI EDUCATIONAL CLASSIFICATION
# =====================================================

with medical_tab:

    st.header("Brain MRI Classification")

    st.caption(
        "تجربة تعليمية لتصنيف صور الرنين المغناطيسي للدماغ "
        "إلى الفئات الأربع التي تعلمها النموذج."
    )

    st.warning(
        "تنبيه طبي: هذا نموذج تعليمي وبحثي فقط، وليس أداة لتشخيص الأورام. "
        "التصنيف لا يثبت وجود ورم ولا ينفيه، ولا يُستخدم لاتخاذ قرارات طبية. "
        "فئة No Tumor تعني فقط أن الصورة تحمل هذا الوسم في مجموعة البيانات."
    )

    if not MEDICAL_MODEL_FILE.exists():

        st.error("لم يتم العثور على النموذج الطبي.")
        st.code("models/brain_mri_mobilenetv2_v2.keras")

    else:

        medical_model = load_model(str(MEDICAL_MODEL_FILE))

        medical_upload_col, medical_result_col = st.columns(
            [1, 1.15],
            gap="large"
        )

        with medical_upload_col:

            st.subheader("1. ارفع صورة MRI")

            medical_file = st.file_uploader(
                "اختر صورة رنين مغناطيسي للدماغ",
                type=["png", "jpg", "jpeg", "bmp"],
                key="brain_mri_upload",
                help=(
                    "استخدم صورة محورية للدماغ مشابهة لصور بيانات التدريب. "
                    "لا ترفع صوراً تحتوي على معلومات تعريفية شخصية."
                )
            )

            medical_preview = None
            medical_file_hash = None

            if medical_file is not None:

                medical_bytes = medical_file.getvalue()
                medical_file_hash = hashlib.sha256(
                    medical_bytes
                ).hexdigest()

                if (
                    st.session_state.get("brain_mri_file_hash")
                    != medical_file_hash
                ):
                    st.session_state.pop(
                        "brain_mri_prediction",
                        None
                    )
                    st.session_state["brain_mri_file_hash"] = (
                        medical_file_hash
                    )

                try:
                    with Image.open(io.BytesIO(medical_bytes)) as source_image:
                        medical_preview = ImageOps.exif_transpose(
                            source_image
                        ).convert("L")

                    st.image(
                        medical_preview,
                        caption="الصورة المرفوعة",
                        use_container_width=True
                    )

                except (UnidentifiedImageError, OSError):
                    st.error("تعذرت قراءة الصورة. اختر ملف صورة صالحاً.")
                    medical_preview = None

            else:
                st.info("ارفع صورة MRI لبدء التجربة.")

        with medical_result_col:

            st.subheader("2. نتيجة التصنيف")

            if medical_preview is not None:

                medical_analyze_clicked = st.button(
                    "🧠 تحليل صورة MRI",
                    type="primary",
                    use_container_width=True,
                    key="brain_mri_analyze_button"
                )

                if medical_analyze_clicked:

                    try:
                        with st.spinner("يقوم النموذج بتحليل الصورة..."):

                            medical_input, processed_medical_image = (
                                preprocess_brain_mri_image(medical_preview)
                            )

                            # Pixel values remain in 0..255 because the
                            # MobileNetV2 rescaling layer is inside the model.
                            medical_probabilities = medical_model.predict(
                                medical_input,
                                verbose=0
                            )[0]

                            if (
                                len(medical_probabilities) != 4
                                or not np.isfinite(medical_probabilities).all()
                            ):
                                raise ValueError(
                                    "أعاد النموذج نتائج غير صالحة."
                                )

                            medical_predicted_index = int(
                                np.argmax(medical_probabilities)
                            )

                            st.session_state["brain_mri_prediction"] = {
                                "file_hash": medical_file_hash,
                                "predicted_index": medical_predicted_index,
                                "probabilities": medical_probabilities.tolist(),
                                "processed_image": np.asarray(
                                    processed_medical_image
                                )
                            }

                    except (ValueError, OSError, tf.errors.OpError) as error:
                        st.error(f"تعذر تحليل الصورة: {error}")

                medical_result = st.session_state.get(
                    "brain_mri_prediction"
                )

                if (
                    medical_result is not None
                    and medical_result.get("file_hash") == medical_file_hash
                ):

                    predicted_index = medical_result["predicted_index"]
                    predicted_class = MEDICAL_CLASSES[predicted_index]
                    probabilities = np.asarray(
                        medical_result["probabilities"],
                        dtype=float
                    )

                    st.success("اكتمل التصنيف التعليمي")

                    st.markdown("### الفئة التي رجّحها النموذج")
                    st.subheader(predicted_class["english"])
                    st.write(predicted_class["arabic"])

                    st.metric(
                        "درجة النموذج لهذه الفئة",
                        f"{probabilities[predicted_index]:.1%}"
                    )

                    medical_probability_df = pd.DataFrame({
                        "الفئة": [item["english"] for item in MEDICAL_CLASSES],
                        "درجة النموذج": probabilities
                    }).sort_values(
                        "درجة النموذج",
                        ascending=False
                    )

                    st.markdown("**مقارنة درجات الفئات الأربع**")
                    st.bar_chart(
                        medical_probability_df.set_index("الفئة"),
                        y="درجة النموذج"
                    )

                    with st.expander("عرض الصورة بعد المعالجة"):
                        st.image(
                            medical_result["processed_image"],
                            caption="صورة رمادية محوّلة إلى RGB ومجهزة بحجم 160×160",
                            width=260
                        )

                    st.caption(
                        "درجات النموذج ليست احتمالات الإصابة بالسرطان، "
                        "ولا تمثل تشخيصاً طبياً."
                    )

            else:
                st.info("ارفع صورة MRI صالحة، ثم اضغط على زر التحليل.")

        st.divider()
        st.subheader("معلومات النموذج الطبي")

        medical_metrics = read_metrics(MEDICAL_METRICS_FILE)

        if medical_metrics:
            test_metrics = medical_metrics.get("test_metrics", {})

            medical_metric_a, medical_metric_b, medical_metric_c = st.columns(3)

            medical_metric_a.metric(
                "دقة الاختبار",
                f"{test_metrics.get('test_accuracy', 0):.2%}"
            )
            medical_metric_b.metric(
                "Macro Precision",
                f"{test_metrics.get('macro_precision', 0):.2%}"
            )
            medical_metric_c.metric(
                "Macro F1",
                f"{test_metrics.get('macro_f1', 0):.2%}"
            )

            st.caption(
                "هذه نتائج اختبار داخلي على مجموعة البيانات المستخدمة في المشروع؛ "
                "لا تثبت الأداء السريري أو صلاحية النموذج للاستخدام الطبي."
            )

        st.markdown(
            "**الفئات التي تعلم النموذج تصنيفها:** "
            "Glioma، Meningioma، No Tumor (وسم مجموعة البيانات)، وPituitary."
        )

        st.warning(
            "لا تستخدم هذا النموذج لتفسير صور المرضى أو اتخاذ قرارات صحية. "
            "النسخة المتاحة من مجموعة البيانات محدودة، ولا توفر معرفات مرضى "
            "تسمح بتقسيم مستقل على مستوى المريض."
        )


# =====================================================
# 6. FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Challenge | Digit Recognition • Industrial AI • Medical MRI Educational Demo"
)
