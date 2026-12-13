# AI Challenge — التعرف على الأرقام المكتوبة باليد

مشروع تعليمي محلي يستخدم شبكة عصبية التفافية (CNN) للتعرف على الأرقام من 0 إلى 9 باستخدام مجموعة MNIST.

## المتطلبات

- Windows 10/11 بنظام 64-bit.
- Python 3.11 (64-bit).
- VS Code مع إضافة Python.
- اتصال إنترنت عند تثبيت المكتبات وتنزيل بيانات MNIST لأول مرة فقط.
- لا يلزم وجود بطاقة رسومية منفصلة؛ التدريب والتوقع يعملان على CPU.

## التجهيز لأول مرة

افتح مجلد المشروع في VS Code، ثم افتح Terminal داخله ونفذ الأوامر التالية:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

إذا منع PowerShell تفعيل البيئة، استخدم هذا الأمر في نافذة Terminal الحالية فقط:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

إذا لم يتعرف Windows على `py -3.11`، ثبّت Python 3.11 إصدار 64-bit ثم أعد فتح VS Code.

## تدريب النموذج

```powershell
python train_model.py --epochs 5
```

في أول تشغيل، سيُنزل البرنامج مجموعة MNIST ويحفظ نسخة داخل `data/mnist.npz`. ثم يدرب النموذج ويحفظه في `models/mnist_cnn.keras`، ويحفظ نتائج الاختبار في `reports/training_metrics.json`.

يمكن تجربة عدد دورات أكبر لاحقاً:

```powershell
python train_model.py --epochs 8
```

## تشغيل واجهة الرسم

بعد نجاح التدريب:

```powershell
streamlit run app.py
```

سيفتح المتصفح تلقائياً على عنوان محلي غالباً `http://localhost:8501`.

## التشغيل دون إنترنت

بعد اكتمال التثبيت والتدريب مرة واحدة، يمكن فصل الإنترنت وتشغيل:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

لنسخ المشروع إلى جهاز آخر وتشغيله دون إنترنت، انقل المجلد كاملاً بما فيه `.venv` (غير موصى به بين أجهزة مختلفة) أو الأفضل جهّز بيئة Python والمكتبات على الجهاز الآخر، ثم انقل على الأقل:

- `models/mnist_cnn.keras`
- `data/mnist.npz` (مهم لإعادة التدريب أو تجارب بيانات الاختبار)
- `reports/training_metrics.json`

## بنية المشروع

```text
AI_Challenge_MNIST/
├── app.py
├── train_model.py
├── requirements.txt
├── README_AR.md
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── preprocessing.py
├── data/
├── models/
└── reports/
```

## ملاحظة علمية

نسبة الثقة التي يعرضها النموذج هي احتمال تنبؤ صادر عن النموذج، وليست ضماناً لصحة الإجابة. أداء النموذج على رسومات الزوار قد يختلف عن أدائه على صور MNIST الأصلية بسبب اختلاف أسلوب الكتابة.
