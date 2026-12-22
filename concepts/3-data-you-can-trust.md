# Data you can trust · ভরসা করার মতো তথ্য

Most medical AI fails here, not in the model. Small studies like one with 53 cases need the most care.

চিকিৎসার বেশিরভাগ এআই মডেলের কারণে নয়, এখানেই ব্যর্থ হয়। ৫৩ জনের মতো ছোট গবেষণায় সবচেয়ে বেশি সাবধান থাকতে হয়।

## 15. Annotation and ground truth · দাগ দেওয়া ও সঠিক উত্তর

**What it is:** A model learns from examples marked by experts. The mark is called the ground truth, but experts also disagree a little. The Dice score measures how well two outlines agree: 1 is perfect, 0 is no overlap.

**Example with data:** Two people outline the same round cell. The second is slightly shifted. Dice is 2 x shared, divided by the sum of both areas.

```python
import numpy as np
from skimage.draw import disk

first, second = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
first[disk((50, 50), 20)] = True
second[disk((50, 56), 20)] = True
dice = 2 * (first & second).sum() / (first.sum() + second.sum())
print("Dice:", round(dice, 2))
```

```output
Dice: 0.81
```

**Picture:** Two outlines on one cell and the part they share.

**Software:** QuPath annotation tools for slides. CVAT or Label Studio for ordinary images. 3D Slicer or ITK-SNAP for CT and MRI.

**সহজ কথায়:** মডেল শেখে বিশেষজ্ঞের দাগ দেওয়া উদাহরণ থেকে। এই দাগকেই ধরা হয় সঠিক উত্তর। তবে বিশেষজ্ঞদেরও একটু অমিল হয়। Dice স্কোর বলে দুটো দাগ কতটা মিলল: ১ মানে পুরো মিল, ০ মানে কোনো মিল নেই।

**উদাহরণ:** দুই ভাইকে একই পুকুরের পাড় ধরে দড়ি টানতে বললেন। দুজনের দড়ি প্রায় এক, তবে একটু এদিক-ওদিক। কতটা মিলল, সেটাই Dice।

**ছবিতে:** এক কোষে দুজনের দাগ, আর মিলে যাওয়া অংশ।

**সফটওয়্যার:** স্লাইডে QuPath। সাধারণ ছবিতে CVAT বা Label Studio। সিটি ও এমআরআই-এ 3D Slicer বা ITK-SNAP।

## 16. Agreement between readers · দুই ডাক্তারের মিল

**What it is:** If two pathologists read the same slides, how often do they agree, beyond what luck alone would give? Cohen's kappa answers: 0 is only luck, 1 is full agreement.

**Example with data:** Two readers score 50 slides (practice numbers). They agree on 35, which is 70%. But luck alone would give 50% here, so kappa is only 0.4.

```python
from sklearn.metrics import cohen_kappa_score

#            both +      only first +  only second +   both -
reader_1 = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
reader_2 = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
same = sum(a == b for a, b in zip(reader_1, reader_2))
print("agree on", same, "of", len(reader_1))
print("kappa:", round(cohen_kappa_score(reader_1, reader_2), 2))
```

```output
agree on 35 of 50
kappa: 0.4
```

**Picture:** The two readers' answers in a table, with agreement on the green diagonal.

**Software:** SPSS: Analyze > Descriptive Statistics > Crosstabs, then Statistics > Kappa. R: package `irr`. Python: `cohen_kappa_score`.

**সহজ কথায়:** দুজন প্যাথলজিস্ট একই স্লাইড দেখলে কত ঘন ঘন একমত হন, কপালগুণে মিলে যাওয়াটা বাদ দিয়ে? কাপ্পা সেটাই বলে: ০ মানে শুধু কপাল, ১ মানে পুরো একমত।

**উদাহরণ:** দুজন লোক কয়েন ছুড়ে হ্যাঁ-না বললেও অর্ধেক সময় মিলে যাবে। তাই "৭০% মিলেছে" শুনতে ভালো, কিন্তু ৫০% তো এমনিই মিলত। কপাল বাদ দিলে কাপ্পা মাত্র ০.৪। সংখ্যাগুলো অনুশীলনের।

**ছবিতে:** দুজনের উত্তরের ছক, সবুজ ঘরে দুজন একমত।

**সফটওয়্যার:** SPSS-এ Crosstabs থেকে Kappa। R-এ irr। পাইথনে cohen_kappa_score।

## 17. Patient-level split · রোগী ধরে ভাগ

**What it is:** Test the model only on patients it has never seen. If patches of one patient are in both training and test, the model can simply recognise the patient. This mistake is called data leakage.

**Example with data:** Below, 40 invented patients have 25 patches each, and the labels are pure coin tosses, so nothing can be learned. Mixing patches still gives a perfect score! Splitting by patient shows the truth: no better than guessing.

```python
import numpy as np
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(0)
patient = np.repeat(np.arange(40), 25)                 # 40 patients, 25 patches each
label = rng.integers(0, 2, 40)[patient]                # a coin toss for every patient
patches = rng.normal(size=(40, 20))[patient] + 0.5 * rng.normal(size=(1000, 20))

model = KNeighborsClassifier(3)
wrong = cross_val_score(model, patches, label, cv=KFold(5, shuffle=True, random_state=0))
right = cross_val_score(model, patches, label, cv=GroupKFold(5), groups=patient)
print(f"patches mixed   : {wrong.mean():.0%}")
print(f"split by patient: {right.mean():.0%}")
```

```output
patches mixed   : 100%
split by patient: 45%
```

**Picture:** Wrong and right ways to split, with the two scores.

**Software:** scikit-learn `GroupKFold`, or `StratifiedGroupKFold`, which also keeps the CHL and NLPHL shares even.

**সহজ কথায়:** মডেলকে পরীক্ষা করবেন শুধু এমন রোগী দিয়ে, যাকে সে আগে দেখেনি। এক রোগীর টুকরা শেখা আর পরীক্ষা দুই জায়গায় থাকলে মডেল রোগ নয়, রোগীকেই চিনে ফেলে। এই ভুলের নাম ডেটা লিকেজ।

**উদাহরণ:** পরীক্ষার প্রশ্ন আগেই পেয়ে গেলে ১০০ পাওয়া সহজ, কিন্তু শেখা কিছুই হয় না। এখানে লেবেলগুলো কয়েন ছুড়ে বানানো, শেখার কিছুই নেই। তবু টুকরা মিশিয়ে দিলে স্কোর ১০০%! রোগী ধরে ভাগ করলে আসল কথা বের হয়: ৪৫%, মানে আন্দাজ।

**ছবিতে:** ভুল ভাগ আর ঠিক ভাগ, সঙ্গে দুই স্কোর।

**সফটওয়্যার:** scikit-learn-এর GroupKFold বা StratifiedGroupKFold।

## 18. Class imbalance · অসমান দল

**What it is:** One group is much bigger than the other. A lazy model can then score high by always naming the big group. Use balanced accuracy, class weights and careful sampling.

**Example with data:** NLPHL is about 5% of Hodgkin lymphoma. In 100 such cases, a model that always says CHL is 95% accurate and finds no NLPHL patient at all.

```python
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score

truth = ["CHL"] * 95 + ["NLPHL"] * 5
lazy = ["CHL"] * 100                                   # always the same answer
print("accuracy         :", accuracy_score(truth, lazy))
print("NLPHL found      :", recall_score(truth, lazy, pos_label="NLPHL"))
print("balanced accuracy:", balanced_accuracy_score(truth, lazy))
```

```output
accuracy         : 0.95
NLPHL found      : 0.0
balanced accuracy: 0.5
```

**Picture:** 100 cases, 5 of them NLPHL, and the lazy model's scores.

**Software:** scikit-learn: `class_weight="balanced"`. PyTorch: `WeightedRandomSampler` or a weight in the loss.

**সহজ কথায়:** এক দল অনেক বড়, আরেক দল ছোট। তখন অলস মডেল সবসময় বড় দলের নাম বলেই বেশি নম্বর পেয়ে যায়। তাই ব্যালান্সড অ্যাকুরেসি দেখতে হয়।

**উদাহরণ:** দারোয়ান সারা রাত ঘুমিয়ে সকালে বলেন, "চোর আসেনি।" ১০০ রাতের ৯৫ রাত কথাটা ঠিক! কিন্তু যে ৫ রাত চোর এসেছিল, একবারও ধরতে পারেননি। এমন দারোয়ান ৯৫% ঠিক হলেও কোনো কাজের নন।

**ছবিতে:** ১০০ জন, তার ৫ জন NLPHL, আর অলস মডেলের স্কোর।

**সফটওয়্যার:** scikit-learn-এ class_weight="balanced"। PyTorch-এ WeightedRandomSampler।

## 19. Augmentation · ছবি বাড়ানো

**What it is:** Make extra training pictures by turning, flipping and slightly changing colours. Tissue has no up or down, so a turned patch is still the same tissue.

**Example with data:** One patch gives 8 versions by turning and flipping alone. Only training pictures are augmented, and only after the split, never before.

```python
import numpy as np
from skimage import data

patch = data.immunohistochemistry()[:128, :128]
versions = [np.rot90(p, turn) for p in (patch, patch[:, ::-1]) for turn in range(4)]
different = {v.tobytes() for v in versions}
print("versions from one patch:", len(different))
```

```output
versions from one patch: 8
```

**Picture:** One patch and its turned, flipped and re-coloured versions.

**Software:** Albumentations, torchvision `transforms`, MONAI transforms (also for 3D).

**সহজ কথায়:** একটা ছবিকে ঘুরিয়ে, উল্টে, রং একটু বদলে শেখার জন্য আরও ছবি বানানো। টিস্যুর তো ওপর-নিচ নেই, ঘোরালেও টিস্যু একই।

**উদাহরণ:** বাচ্চাকে বিড়াল চেনাচ্ছেন। বসা, শোয়া, ডানে তাকানো, বাঁয়ে তাকানো, সব ছবি দেখালে যেকোনো বিড়াল চিনবে। এক টুকরা থেকে শুধু ঘুরিয়ে-উল্টেই ৮টা হয়। তবে আগে ভাগ, পরে বাড়ানো।

**ছবিতে:** একটা টুকরা আর তার ঘোরানো, উল্টানো, রং বদলানো রূপ।

**সফটওয়্যার:** Albumentations, torchvision transforms, MONAI।

## 20. Privacy and ethics · গোপনীয়তা ও নৈতিকতা

**What it is:** Patient data needs ethics approval and must be de-identified: names, dates, hospital numbers and slide labels are removed. A code replaces the name, and the key stays locked in the hospital.

**Example with data:** An invented record is cleaned below. Exact age becomes an age group. With rare diseases even a few harmless facts together can point to one person, so share only group totals in public.

```python
record = {"name": "Example Person", "hospital_no": "A-1234", "biopsy_date": "2024-03-05",
          "age": 34, "sex": "F", "gata3_percent": 60}          # invented

def clean(r, code):
    low = r["age"] // 10 * 10
    return {"case": code, "age_group": f"{low}-{low + 9}", "sex": r["sex"],
            "gata3_percent": r["gata3_percent"]}

print(clean(record, "case_001"))
```

```output
{'case': 'case_001', 'age_group': '30-39', 'sex': 'F', 'gata3_percent': 60}
```

**Picture:** The same invented record before and after cleaning.

**Software:** Slide labels: remove the label and macro images when exporting. DICOM: pydicom or the RSNA Anonymizer. Always check by eye.

**সহজ কথায়:** রোগীর তথ্য নিয়ে কাজ করতে এথিকস কমিটির অনুমতি লাগে, আর পরিচয় মুছতে হয়: নাম, তারিখ, হাসপাতালের নম্বর, স্লাইডের লেবেল। নামের জায়গায় একটা কোড, আর কোডের খাতা থাকে হাসপাতালে তালাবন্ধ।

**উদাহরণ:** গ্রামে যদি বলেন, "এক শিক্ষক, বয়স ৩৪, গত মার্চে অসুস্থ হয়েছিলেন," নাম না বললেও সবাই বুঝে যায় কে। বিরল রোগেও তাই। এ জন্য সবার সামনে শুধু মোট হিসাব দেওয়া হয়, একজন একজন করে নয়।

**ছবিতে:** একটা বানানো রেকর্ড, পরিচয় মোছার আগে ও পরে।

**সফটওয়্যার:** স্লাইড রপ্তানির সময় লেবেলের ছবি বাদ দিন। DICOM-এ pydicom বা RSNA Anonymizer। শেষে নিজের চোখে দেখে নিন।
