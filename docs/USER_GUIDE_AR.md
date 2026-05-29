# دليل المستخدم (بالعربية)

## التثبيت

### 1. تشغيل سكريبت Bootstrap

```bash
# Linux / Mac
bash scripts/bootstrap.sh

# Windows
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

سيقوم السكريبت بـ:
1. إنشاء بيئة Python افتراضية
2. تثبيت كل المكتبات
3. التحقق من وجود Ollama
4. تنزيل النماذج (~40GB إجمالاً)
5. تحويل ملف التصنيفات

## التشغيل

### الطريقة 1: واجهة Streamlit (موصى بها)

```bash
streamlit run ui/app.py
```

ستفتح على `http://localhost:8501` بأربعة تابات:
- **Upload** — رفع الملف ومعاينة
- **Process** — التشغيل مع متابعة حية
- **View Results** — تصفح النتائج وفلترتها
- **About** — معلومات النظام

### الطريقة 2: من Terminal

```bash
python scripts/run_classification.py data/inputs/cases.xlsx
```

### الطريقة 3: Jupyter Notebook

```bash
jupyter notebook notebooks/01_explore.ipynb
```

## فهم عمود الـ AI Confidence

مثال: `87% [High] · Sec:95 Cat:88 SubC:82 Cause:78 Close:92`

- `87%` — الدرجة الإجمالية المركبة
- `[High]` — المستوى (High ≥ 85%, Medium ≥ 65%, Low < 65%)
- `⚠` (إذا ظهرت) — على الأقل عمود واحد تحت حد المراجعة
- التفصيل لكل عمود: Sec / Cat / SubC / Cause / Close

**النقطة الجوهرية**: الدرجة **محسوبة** من 6 مصادر موضوعية، وليست ادعاء من LLM:
1. تشابه الـ embeddings مع الحالات السابقة
2. قوة المطابقة مع التصنيفات
3. الاتساق التاريخي
4. توافق LLM مع المصادر الأخرى
5. صحة المخرجات (JSON صالح، قيم مسموحة)
6. فحوصات القواعد

## فهم عمود الـ Sufficient Closure

| القيمة | المعنى |
|---|---|
| `Yes` | الحل يعالج المشكلة بوضوح |
| `Partial` | يعالج جزء / تم التحويل / خطوة وسيطة |
| `No` | فاضي / غامض / إغلاق إداري بدون حل |

**القرار يأتي من**:
- **Rules** (40-60% من الحالات) — قواعد حتمية وفورية
- **LLM** (الحالات الغامضة فقط) — يحكم بناء على السياق

## تخصيص الإعدادات

كل الإعدادات في `config/settings.yaml`:

### تغيير أسماء الأعمدة
```yaml
data:
  input_fields:
    info_field: "case_description"   # غيّر حسب اسم العمود عندك
    resolution_field: "fix_notes"
```

### إضافة قواعد Closure جديدة
```yaml
closure_rules:
  auto_no_markers:
    - "غير محدد"          # إضافة كلمة عربية
  auto_partial_patterns:
    - "تم التحويل"
    - "تمت الإحالة"
    - "نمط جديد"
```

## نظام الذاكرة الثلاثي

النظام **يتعلم** من كل تشغيل:

| المستوى | الآلية | السرعة | معدل الإصابة (بحلول الشهر 3) |
|---|---|---|---|
| 1: Pattern Cache | xxh64 hash | <1ms | ~50% |
| 2: Semantic Memory | BGE-M3 vectors | ~20ms | ~35% |
| 3: Auto-Dictionary | مطابقة fuzzy | (مدمج) | (مفردات) |

**النتيجة**: كل تشغيل شهري يصير أسرع وأدق بدون إعادة تدريب.

## استكشاف الأخطاء

### "Ollama not running"
```bash
ollama serve
ollama pull qwen2.5:32b-instruct-q4_K_M
ollama pull deepseek-r1:32b-qwen-distill-q4_K_M
```

### الأعمدة المطلوبة مفقودة
إما إعادة تسمية الأعمدة في الملف، أو تعديل `config/settings.yaml`.

### بطء الأداء
- التشغيل الأول هو الأبطأ (لا يوجد cache)
- التشغيلات اللاحقة تستفيد من الذاكرة
- تأكد من استخدام GPU (`nvidia-smi`)

### نفاد ذاكرة GPU
قلل التزامن في `config/settings.yaml`:
```yaml
llm:
  max_concurrent_requests: 2
```

## أفضل الممارسات

1. **ابدأ بعينة صغيرة** (1000 سجل) للتحقق من الأداء قبل الملف الكامل
2. **راجع الصفوف المُعلَّمة بـ ⚠** — هذه الحالات منخفضة الثقة تستفيد من مراجعة بشرية
3. **لا تمسح الذاكرة بين التشغيلات الشهرية** — النظام يصير أذكى مع الوقت
4. **خصّص قواعد الـ Closure** حسب بياناتك — إضافة العبارات الشائعة يسرّع المعالجة
5. **اعمل نسخة احتياطية من `data/cache/` و `data/vectors/`** — تحتوي المفردات المتعلّمة
