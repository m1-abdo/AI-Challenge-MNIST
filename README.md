<div align="center">

# AI Challenge
### Interactive Artificial Intelligence Laboratory

**من البيانات إلى التعلم، ومن التعلم إلى التنبؤ.**

[![Open App](https://img.shields.io/badge/Live%20Demo-Open%20App-0E7490?style=for-the-badge)](https://ai-challenge-mnist-fcnhuydwcd8ywwxurev67i.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

**An educational, interactive showcase of computer vision and deep learning across handwriting, industrial inspection, and medical-image classification.**

</div>

---

## نبذة عن المشروع

**AI Challenge** مختبر تفاعلي لتطبيقات الذكاء الاصطناعي والرؤية الحاسوبية (Computer Vision). يجمع المشروع ثلاثة نماذج مستقلة، دُرّب كل منها على مجموعة بيانات ومهمة مختلفة، ويتيح للزائر تجربة النماذج مباشرة من المتصفح ومشاهدة نتائج التصنيف ودرجات الفئات.

لا يقتصر الهدف على عرض نتيجة نموذج جاهز؛ بل توضيح دورة العمل الأساسية لمشاريع تعلم الآلة: **جمع البيانات وتجهيزها ← تدريب النموذج ← تقييمه ← دمجه في تطبيق قابل للاستخدام**.

**[جرّب التطبيق مباشرة](https://ai-challenge-mnist-fcnhuydwcd8ywwxurev67i.streamlit.app/)**

## التجارب المتاحة

### 1. Digit Recognition — التعرف على الأرقام المكتوبة باليد

- يرسم المستخدم رقماً من 0 إلى 9 على لوحة تفاعلية.
- تُحوّل اللوحة إلى صورة رقمية ويُجهّز الإدخال بما يتوافق مع نموذج MNIST.
- يصنّف نموذج CNN الصورة إلى واحدة من عشرة أرقام، ويعرض درجات الفئات.
- مجموعة البيانات: **MNIST**، وتتضمن 60,000 صورة تدريب و10,000 صورة اختبار، بصور رمادية أصلية بحجم 28×28 بكسل. [المصدر](https://keras.io/api/datasets/mnist/).

### 2. Industrial AI Inspector — تصنيف عيوب أسطح الفولاذ

- يرفع المستخدم صورة مقربة لسطح فولاذ.
- يحوّل التطبيق الصورة إلى Grayscale ويعيد تحجيمها إلى 128×128 ثم يطبع قيم البكسلات إلى المجال 0–1.
- يصنّف نموذج CNN الصورة إلى واحدة من ست فئات في مجموعة NEU-CLS:

| الرمز | الفئة | الوصف بالعربية |
|---|---|---|
| CR | Crazing | تشققات السطح |
| IN | Inclusion | شوائب |
| PA | Patches | بقع سطحية |
| PS | Pitted Surface | أسطح منقّرة |
| RS | Rolled-in Scale | قشور الدرفلة |
| SC | Scratches | خدوش |

- مجموعة NEU-CLS المستخدمة تحتوي على **1,800 صورة رمادية**، بواقع 300 صورة لكل فئة، وبحجم أصلي 200×200 بكسل. [مرجع عن المجموعة](https://www.mdpi.com/1996-1944/13/20/4629).
- **نتيجة الاختبار المسجلة في هذا المشروع: 95.19%** على مجموعة اختبار من 270 صورة (257 تصنيفاً صحيحاً من 270).

> **حدود مهمة:** مجموعة NEU-CLS المستخدمة تتضمن ست فئات عيوب فقط ولا تتضمن فئة للمنتج السليم. لذلك يختار النموذج أقرب فئة من الفئات الست لكل صورة؛ ولا يجوز تفسير النتيجة على أنها حكم بأن المنتج سليم أو معيب، كما أن النموذج ليس نظام فحص صناعي معتمداً.

### 3. Medical AI — تصنيف صور MRI للدماغ

- يرفع المستخدم صورة رنين مغناطيسي للدماغ (MRI).
- يجهّز التطبيق الصورة كصورة رمادية، ثم يحولها إلى RGB ويعيد تحجيمها إلى 160×160 بكسل.
- يستخدم التطبيق نموذج **MobileNetV2** مع Transfer Learning وFine-Tuning لتصنيف الصورة إلى إحدى الفئات الأربع:
  - Glioma
  - Meningioma
  - No Tumor (dataset label)
  - Pituitary
- النسخة المتاحة من مستودع البيانات المستخدم تحتوي على **1,311 صورة**؛ وهي عينة من المجموعة المجمعة الأكبر. [صفحة مجموعة البيانات](https://huggingface.co/datasets/AIOmarRehan/Brain_Tumor_MRI_Dataset).
- **نتيجة الاختبار المسجلة للنموذج V2: 81.22% Accuracy و79.40% Macro F1** على مجموعة اختبار من 197 صورة.

> **تنبيه طبي:** هذا النموذج تجربة تعليمية لتصنيف صور من مجموعة بيانات عامة، وليس أداة لتشخيص الأورام أو نفيها أو اتخاذ قرار علاجي. تصنيف `No Tumor` يعني أن الصورة تحمل هذا الوسم في مجموعة البيانات، ولا يثبت أن الصورة طبيعية. النسخة المستخدمة لا توفر معرفات المرضى؛ لذلك كان التقسيم على مستوى الصور ولا يضمن فصل صور المريض نفسه بين المجموعات. لا تستخدم صور مرضى أو بيانات صحية شخصية في التطبيق العام.

---

## التقنيات المستخدمة

| التقنية | الاستخدام |
|---|---|
| Python | لغة البرمجة الأساسية |
| TensorFlow / Keras | بناء النماذج وتدريبها وتشغيل التنبؤ |
| CNN | تصنيف الأرقام وصور عيوب الفولاذ |
| MobileNetV2 | نموذج طبي مبني على Transfer Learning |
| NumPy | تمثيل الصور ومعالجة المصفوفات الرقمية |
| Pandas | تنظيم النتائج والجداول |
| Pillow (PIL) | قراءة الصور وتحويلها وتغيير أحجامها |
| Streamlit | بناء واجهة الويب التفاعلية |
| streamlit-drawable-canvas | لوحة رسم الأرقام |
| GitHub | إدارة الشيفرة والنسخ |
| Streamlit Community Cloud | استضافة التطبيق |

## كيف يعمل التطبيق؟

1. **Input:** رسم رقم أو رفع صورة.
2. **Preprocessing:** قراءة الصورة، تحويل الألوان، تغيير الحجم، وتطبيع القيم عند الحاجة.
3. **Inference:** تحميل النموذج المدرب المناسب وتمرير الصورة إليه.
4. **Classification:** إنتاج درجات الفئات واختيار الفئة ذات أعلى درجة.
5. **Visualization:** عرض التصنيف ودرجات الفئات ومعلومات تقييم النموذج.

تُحمّل النماذج عند الحاجة وتُخزّن مواردها باستخدام `st.cache_resource` لتجنب إعادة تحميلها مع كل تفاعل في الصفحة.

## نتائج النماذج

| التجربة | النموذج | مجموعة الاختبار | النتيجة المسجلة |
|---|---|---:|---:|
| Digit Recognition | CNN على MNIST | 10,000 صورة في مجموعة MNIST القياسية | راجع تقرير `reports/training_metrics.json` إن كان متاحاً |
| Industrial AI | CNN مخصص | 270 صورة | **95.19% Accuracy** |
| Brain MRI V2 | MobileNetV2 Fine-Tuning | 197 صورة | **81.22% Accuracy / 79.40% Macro F1** |

هذه النتائج تخص تقسيمات البيانات المستخدمة في المشروع، ولا تمثل ضماناً للأداء على بيانات جديدة من بيئات مختلفة. لا تقارن دقة المهام المختلفة مباشرة؛ فمجموعات البيانات وعدد الفئات وطبيعة الصور مختلفة.

## تشغيل المشروع محلياً

### المتطلبات

- Python 3.13 (الإصدار المستخدم في بيئة التطوير المحلية لهذا المشروع).
- مساحة تخزين كافية لملفات النماذج.
- اتصال بالإنترنت عند تثبيت المكتبات أو تنزيل ملفات النماذج والبيانات لأول مرة.

### التثبيت

```powershell
# 1. Clone the repository
git clone https://github.com/m1-abdo/AI-Challenge-MNIST.git
cd AI-Challenge-MNIST

# 2. Create a virtual environment
py -3.13 -m venv .venv

# 3. Activate it (PowerShell)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# 4. Install application dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 5. Run the app
python -m streamlit run app.py
```

سيفتح Streamlit التطبيق محلياً، عادةً على `http://localhost:8501`.

### ملفات النماذج المطلوبة لتشغيل التجارب

تأكد من وجود ملفات النماذج التي يشير إليها `app.py`:

```text
models/
├── mnist_cnn.keras
├── neu_surface_defects_v2_deploy.keras
└── brain_mri_mobilenetv2_v2.keras
```

وتقارير التقييم:

```text
reports/
├── training_metrics.json
├── neu_training_metrics_v2.json
└── brain_mri_metrics_v2.json
```

إذا لم يتوفر ملف نموذج، ستظهر رسالة توضح النموذج المفقود. لا يحتوي المستودع على مجموعات الصور التدريبية؛ تُجهّز البيانات محلياً وفق تعليمات كل مجموعة.

## تجهيز البيانات والتدريب

ملف `requirements.txt` مخصص لتشغيل التطبيق المنشور. أما تجهيز مجموعة Brain MRI من ملف Parquet فيحتاج إلى مكتبة `datasets` الإضافية، ويمكن تثبيتها محلياً عند الحاجة:

```powershell
python -m pip install -r requirements-data.txt
```

تُحفظ مجموعات البيانات محلياً داخل `data/` ولا ينبغي رفعها إلى مستودع GitHub. ملفات التدريب وتقاريرها مفيدة لإعادة التجارب وتوثيق النتائج، لكن تشغيل التطبيق المنشور يحتاج إلى ملفات النماذج وتقارير المقاييس المشار إليها أعلاه.

## النشر على Streamlit Community Cloud

1. تأكد من رفع `app.py` و`requirements.txt` وملفات النماذج المطلوبة إلى مستودع GitHub.
2. افتح [Streamlit Community Cloud](https://share.streamlit.io/).
3. اربط حساب GitHub واختر المستودع والفرع `main` وملف التشغيل `app.py`.
4. ينشئ Streamlit بيئة التطبيق اعتماداً على `requirements.txt` ويشغل الواجهة. [دليل النشر الرسمي](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## هيكل المشروع

```text
AI-Challenge-MNIST/
├── app.py
├── requirements.txt
├── requirements-data.txt
├── src/
│   └── preprocessing.py
├── models/
│   ├── mnist_cnn.keras
│   ├── neu_surface_defects_v2_deploy.keras
│   └── brain_mri_mobilenetv2_v2.keras
├── reports/
│   ├── training_metrics.json
│   ├── neu_training_metrics_v2.json
│   └── brain_mri_metrics_v2.json
├── data/                 # Local only; not committed
└── samples/              # Local demo samples; not committed
```

## حدود المشروع والمسؤولية

- المشروع نموذج تعليمي وتجريبي، وليس منتجاً صناعياً أو طبياً معتمداً.
- مخرجات Softmax هي درجات النموذج بين الفئات المعروفة، وليست بالضرورة احتمالات معايرة للواقع.
- المصنفات الحالية لا تملك آلية موثوقة لاكتشاف الصور الخارجة عن نطاق بيانات التدريب؛ قد تُسند صورة غير مناسبة إلى إحدى الفئات المتاحة.
- نموذج الفولاذ لا يملك فئة `Normal` ولا يحدد موضع العيب أو حدوده.
- نموذج MRI لا يحدد موضع الورم ولا يثبت وجود مرض أو ينفيه، ولا ينبغي استخدامه لاتخاذ قرارات صحية.
- نتائج الاختبار الحالية مرتبطة بمجموعات البيانات والتقسيمات المستخدمة أثناء التطوير، وتحتاج إلى تحقق خارجي مستقل قبل أي استخدام واقعي.
- لا ترفع صور المرضى أو بيانات شخصية أو ملفات سرية إلى النسخة العامة من التطبيق.

## مصادر البيانات

- [MNIST — Keras Dataset Documentation](https://keras.io/api/datasets/mnist/)
- [NEU-CLS — Steel Surface Defect Dataset Reference](https://www.mdpi.com/1996-1944/13/20/4629)
- [Brain Tumor MRI Dataset — Hugging Face](https://huggingface.co/datasets/AIOmarRehan/Brain_Tumor_MRI_Dataset)

يرجى مراجعة شروط الاستخدام والإسناد الخاصة بالمصادر الأصلية قبل إعادة توزيع البيانات أو استخدامها في منتج تجاري. نشر هذا المستودع لا يعني امتلاك حقوق مجموعات البيانات الأصلية.

---

<div align="center">

**AI Challenge — From Data to Intelligent Applications.**

</div>
