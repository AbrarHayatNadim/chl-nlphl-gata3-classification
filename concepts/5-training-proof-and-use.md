# Training, proof and real use · শেখানো, প্রমাণ ও ব্যবহার

A model is only worth something if you can show how well it works on new patients, how sure you are, and how it will be used safely.

মডেলের দাম তখনই, যখন দেখাতে পারবেন নতুন রোগীতে সে কেমন, আপনি কতটা নিশ্চিত, আর কীভাবে নিরাপদে ব্যবহার হবে।

## 29. Loss and learning rate · ভুলের মাপ ও শেখার গতি

**What it is:** The loss is one number for how wrong the model is. Training lowers it in small steps. The learning rate is the step size: too small is slow, too big jumps past the goal.

**Example with data:** We want one weight to reach 3. After 20 steps, a rate of 0.01 is still far away, 0.1 is almost there, and 1.1 has run off completely.

```python
def train(rate, steps=20):
    weight = 0.0
    for _ in range(steps):
        slope = 2 * (weight - 3)          # slope of the loss (weight - 3) squared
        weight -= rate * slope
    return weight

for rate in [0.01, 0.1, 1.1]:
    print("rate", rate, "-> weight", round(train(rate), 2))
```

```output
rate 0.01 -> weight 1.0
rate 0.1 -> weight 2.97
rate 1.1 -> weight -112.01
```

**Picture:** The loss over 20 steps for the three rates.

**Software:** PyTorch: `nn.CrossEntropyLoss`, `torch.optim.AdamW`. Watch the curve in TensorBoard or Weights & Biases.

**সহজ কথায়:** লস হলো এক সংখ্যায় মডেল কতটা ভুল। শেখানো মানে ছোট ছোট পায়ে সেটা কমানো। পায়ের মাপ হলো লার্নিং রেট: খুব ছোট হলে দেরি, খুব বড় হলে লক্ষ্য পেরিয়ে যায়।

**উদাহরণ:** রেডিওর স্টেশন ধরছেন। খুব আস্তে ঘোরালে সারা দিন লাগে, জোরে ঘোরালে স্টেশন পার হয়ে যায়। ঠিকমতো ঘোরালে গান বাজে। লক্ষ্য ৩: ০.১ হারে প্রায় পৌঁছায়, ১.১ হারে ছিটকে যায়।

**ছবিতে:** তিন হারে ২০ পায়ে ভুল কীভাবে বদলায়।

**সফটওয়্যার:** PyTorch-এ CrossEntropyLoss ও AdamW। রেখা দেখতে TensorBoard বা Weights & Biases।

## 30. Overfitting · মুখস্থ করা

**What it is:** The model remembers the training cases instead of learning the rule. It is perfect at home and poor on new patients. Simpler models, regularization, dropout, augmentation and stopping early all help.

**Example with data:** Trees on the 569 biopsies. With no limit, the tree is 100% right on cases it has seen and 90.6% on new ones. With only 3 levels it gets 97.5% and 91.8%: worse at home, better on new patients.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

d = load_breast_cancer()
cancer = (d.target == 0).astype(int)
a, b, ya, yb = train_test_split(d.data, cancer, test_size=0.3, stratify=cancer, random_state=0)
for levels in [1, 3, None]:
    tree = DecisionTreeClassifier(max_depth=levels, random_state=0).fit(a, ya)
    print(f"levels {levels}: seen {tree.score(a, ya):.1%}, new {tree.score(b, yb):.1%}")
```

```output
levels 1: seen 93.5%, new 86.0%
levels 3: seen 97.5%, new 91.8%
levels None: seen 100.0%, new 90.6%
```

**Picture:** Score on seen and new cases as the tree grows. The gap between them is overfitting.

**Software:** scikit-learn `validation_curve`. In PyTorch: weight decay, `nn.Dropout`, early stopping.

**সহজ কথায়:** মডেল নিয়ম না শিখে উদাহরণগুলো মুখস্থ করে ফেলে। চেনা কেসে নিখুঁত, নতুন রোগীতে দুর্বল।

**উদাহরণ:** যে ছাত্র গাইডবইয়ের উত্তর মুখস্থ করে, একই প্রশ্ন এলে ১০০ পায়, প্রশ্ন একটু ঘুরিয়ে দিলেই আটকে যায়। এখানেও সীমাহীন গাছ চেনা কেসে ১০০%, নতুনে ৯০.৬%। মাত্র ৩ ধাপের গাছ নতুনে ৯১.৮%, মানে আরও ভালো।

**ছবিতে:** গাছ বড় হলে চেনা আর নতুন কেসে স্কোর। মাঝের ফাঁকটাই ওভারফিটিং।

**সফটওয়্যার:** scikit-learn-এর validation_curve। PyTorch-এ weight decay, Dropout, early stopping।

## 31. Cross-validation · পালা করে পরীক্ষা

**What it is:** Cut the cases into parts, for example five. Train on four, test on the fifth, and repeat until every part has been the test once. With few patients this uses every case and shows how much the score moves.

**Example with data:** Five rounds on the 569 biopsies give scores between 97.4% and 99.1%. For a study with 53 cases, each of five test parts would have only 10 or 11 patients, so one patient changes the score by about 10%.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = load_breast_cancer()
model = make_pipeline(StandardScaler(), LogisticRegression())   # scaling is inside, so no leakage
scores = cross_val_score(model, d.data, d.target, cv=5)
print([f"{s:.1%}" for s in scores])
print(f"average {scores.mean():.1%}")
print(f"one patient in a test part of 11: {1 / 11:.0%}")
```

```output
['98.2%', '98.2%', '97.4%', '97.4%', '99.1%']
average 98.1%
one patient in a test part of 11: 9%
```

**Picture:** The five rounds. Orange is the part being tested.

**Software:** scikit-learn: `StratifiedKFold`, `StratifiedGroupKFold`, `LeaveOneOut`. R: `caret` or `tidymodels`.

**সহজ কথায়:** কেসগুলো ধরুন পাঁচ ভাগ করলেন। চার ভাগে শেখালেন, এক ভাগে পরীক্ষা। এভাবে পালা করে প্রতিটা ভাগ একবার পরীক্ষায় আসে। রোগী কম হলে এতে সব কেস কাজে লাগে।

**উদাহরণ:** পাঁচ বোন পালা করে রাঁধেন, বাকি চারজন চেখে নম্বর দেন। এক দিনের রান্না দেখে নয়, পাঁচ দিনের গড় দেখে বিচার। ৫৩ জনের গবেষণায় প্রতি ভাগে মাত্র ১০-১১ জন, তাই একজনেই স্কোর প্রায় ১০% নড়ে যায়।

**ছবিতে:** পাঁচ পালা। কমলা অংশটা পরীক্ষার।

**সফটওয়্যার:** scikit-learn-এর StratifiedKFold, StratifiedGroupKFold, LeaveOneOut। R-এ caret।

## 32. Confusion matrix, sensitivity, specificity · কতজন ঠিক, কতজন ভুল

**What it is:** Count four boxes: correctly positive, missed, false alarm, correctly negative. Sensitivity: of those who have it, how many were found? Specificity: of those who don't, how many were cleared?

**Example with data:** Real published numbers (Rashad et al., 2022): GATA3 was positive in 49 of 60 CHL cases and in 0 of 10 NLPHL cases. Used as a test for CHL, sensitivity is 82% and specificity 100%. But of the 21 negative cases, 11 were still CHL, so a negative GATA3 does not prove NLPHL.

```python
found, missed = 49, 11            # CHL: GATA3 positive, negative
false_alarm, cleared = 0, 10      # NLPHL: GATA3 positive, negative
print(f"sensitivity: {found / (found + missed):.1%}")
print(f"specificity: {cleared / (cleared + false_alarm):.1%}")
print(f"positive means CHL  : {found / (found + false_alarm):.1%}")
print(f"negative means NLPHL: {cleared / (cleared + missed):.1%}   (in this group of cases)")
```

```output
sensitivity: 81.7%
specificity: 100.0%
positive means CHL  : 100.0%
negative means NLPHL: 47.6%   (in this group of cases)
```

**Picture:** The four boxes with the published counts.

**Software:** scikit-learn `confusion_matrix`, `classification_report`. SPSS: Crosstabs. MedCalc: Diagnostic test.

**সহজ কথায়:** চারটা ঘর গুনুন: ঠিক ধরেছে, ফসকে গেছে, ভুল সংকেত, ঠিকভাবে বাদ দিয়েছে। সেনসিটিভিটি: যাদের আছে তাদের কতজন ধরা পড়ল? স্পেসিফিসিটি: যাদের নেই তাদের কতজন ঠিকভাবে বাদ গেল?

**উদাহরণ:** মাছ ধরার জাল। পুকুরের ৬০টা রুইয়ের ৪৯টা উঠল, ১১টা ফসকাল: সেনসিটিভিটি ৮২%। ১০টা ব্যাঙের একটাও জালে ওঠেনি: স্পেসিফিসিটি ১০০%। এগুলো আসল প্রকাশিত সংখ্যা: ৬০ জন CHL-এর ৪৯ জনে GATA3 পজিটিভ, ১০ জন NLPHL-এর কারও নয়। তবে নেগেটিভ ২১ জনের ১১ জনই CHL, তাই নেগেটিভ মানেই NLPHL নয়।

**ছবিতে:** প্রকাশিত সংখ্যা দিয়ে চারটা ঘর।

**সফটওয়্যার:** scikit-learn-এর confusion_matrix। SPSS-এর Crosstabs। MedCalc।

## 33. ROC, AUC and the cut-off · আরওসি, এইউসি ও সীমা

**What it is:** A model gives a chance, and you choose the cut-off. A low cut-off misses fewer patients but raises more false alarms. The ROC curve shows every choice, and AUC sums it up: 0.5 is guessing, 1 is perfect.

**Example with data:** On 171 new biopsies the AUC is 0.992. Moving the cut-off from 50% to 20% cuts missed cancers from 4 to 3, but false alarms rise from 4 to 13.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = load_breast_cancer()
cancer = (d.target == 0).astype(int)
a, b, ya, yb = train_test_split(d.data, cancer, test_size=0.3, stratify=cancer, random_state=0)
chance = make_pipeline(StandardScaler(), LogisticRegression()).fit(a, ya).predict_proba(b)[:, 1]
print("AUC:", round(roc_auc_score(yb, chance), 3))
for cut in [0.5, 0.2]:
    ok, alarm, missed, found = confusion_matrix(yb, chance > cut).ravel().tolist()
    print(f"cut-off {cut:.0%}: missed {missed}, false alarms {alarm}")
```

```output
AUC: 0.992
cut-off 50%: missed 4, false alarms 4
cut-off 20%: missed 3, false alarms 13
```

**Picture:** The ROC curve with both cut-offs marked.

**Software:** scikit-learn `roc_curve`. R: `pROC`. SPSS: Analyze > Classify > ROC Curve.

**সহজ কথায়:** মডেল দেয় সম্ভাবনা, সীমা ঠিক করেন আপনি। সীমা কম রাখলে রোগী কম ফসকায়, কিন্তু ভুল সংকেত বাড়ে। ROC রেখা সব সীমার ফল দেখায়, AUC তার সারকথা: ০.৫ মানে আন্দাজ, ১ মানে নিখুঁত।

**উদাহরণ:** ধোঁয়ার অ্যালার্ম খুব স্পর্শকাতর হলে রান্নার ধোঁয়াতেও বাজে, কম হলে আগুন লাগলেও চুপ। কোথায় রাখবেন, সেটা ভেবে ঠিক করতে হয়। এখানে সীমা ৫০% থেকে ২০% করলে ফসকানো ৪ থেকে ৩, কিন্তু ভুল সংকেত ৪ থেকে ১৩।

**ছবিতে:** ROC রেখা, দুটো সীমা চিহ্ন দেওয়া।

**সফটওয়্যার:** scikit-learn-এর roc_curve। R-এ pROC। SPSS-এ Analyze > Classify > ROC Curve।

## 34. Confidence interval · কতটা নিশ্চিত

**What it is:** A score from a few patients is only an estimate. The 95% confidence interval gives the range of true values that fit the data. Few patients give a wide range.

**Example with data:** In the published study all 10 NLPHL cases were GATA3 negative: specificity 100%. But with only 10 cases, the true value could be as low as 72%. Always report the interval beside the score.

```python
from scipy.stats import binomtest

for name, right, total in [("sensitivity", 49, 60), ("specificity", 10, 10)]:
    ci = binomtest(right, total).proportion_ci(method="wilson")
    print(f"{name}: {right}/{total} = {right / total:.0%}, 95% CI {ci.low:.0%} to {ci.high:.0%}")
```

```output
sensitivity: 49/60 = 82%, 95% CI 70% to 89%
specificity: 10/10 = 100%, 95% CI 72% to 100%
```

**Picture:** The two scores with their ranges, and how the range shrinks if there were more cases.

**Software:** SciPy, statsmodels, R `binom`, MedCalc. For AUC: bootstrap, or DeLong in R `pROC`.

**সহজ কথায়:** অল্প রোগী থেকে পাওয়া স্কোর একটা আন্দাজ মাত্র। ৯৫% কনফিডেন্স ইন্টারভাল বলে আসল মানটা কোন সীমার মধ্যে থাকতে পারে। রোগী কম হলে সীমাটা চওড়া।

**উদাহরণ:** নতুন হোটেলে এক দিন খেয়ে বললেন, "সবসময় ভালো রাঁধে।" একশো দিন খেয়ে বললে কথার জোর বেশি। ১০ জনের ১০ জনই ঠিক, শুনতে ১০০%, কিন্তু আসলটা ৭২%-ও হতে পারে।

**ছবিতে:** দুই স্কোর আর তাদের সীমা, আর রোগী বাড়লে সীমা কীভাবে ছোট হয়।

**সফটওয়্যার:** SciPy, statsmodels, R-এর binom, MedCalc। AUC-র জন্য R-এর pROC।

## 35. Statistical test and p-value · পরিসংখ্যানের পরীক্ষা

**What it is:** Could this difference be only luck? The p-value is the chance of seeing a difference at least this big if there were really none. For small tables use Fisher's exact test.

**Example with data:** 49 of 60 against 0 of 10. Fisher's test gives a p-value of about 0.0000009, so luck is a very poor explanation. A small p-value does not tell how useful the marker is; for that, look at sensitivity and specificity.

```python
from scipy.stats import fisher_exact

table = [[49, 11],     # CHL: GATA3 positive, negative
         [0, 10]]      # NLPHL
print(f"p = {fisher_exact(table).pvalue:.1e}")
```

```output
p = 8.9e-07
```

**Picture:** The positive share in the two groups.

**Software:** SPSS: Crosstabs, then Statistics > Chi-square, which also gives Fisher's exact test for a 2 x 2 table. R `fisher.test`. GraphPad Prism. For numbers such as H-scores in two groups: Mann-Whitney U test.

**সহজ কথায়:** এই তফাত কি শুধু কপাল? আসলে কোনো তফাত না থাকলে এত বড় (বা আরও বড়) তফাত দেখার সম্ভাবনাই p-value। ছোট ছকের জন্য ফিশারের পরীক্ষা।

**উদাহরণ:** একজন কয়েন ছুড়ে টানা বিশবার শাপলা তুললেন। হয় অবিশ্বাস্য কপাল, নয়তো কয়েনটাই আলাদা। ৬০-এর ৪৯ আর ১০-এর ০, এমন তফাত কপালে হওয়ার সম্ভাবনা দশ লাখে একবারেরও কম। তবে p ছোট মানেই পরীক্ষাটা কাজের, তা নয়।

**ছবিতে:** দুই দলে কত ভাগ পজিটিভ।

**সফটওয়্যার:** SPSS-এ Crosstabs > Statistics > Chi-square (২ × ২ ছকে ফিশারও দেখায়)। R-এ fisher.test। GraphPad Prism। H-score-এর মতো সংখ্যার জন্য Mann-Whitney U।

## 36. Calibration · কথার ঠিক থাকা

**What it is:** When the model says "80%", it should be right about 80 times in 100. A model can sort patients well and still give wrong percentages.

**Example with data:** The Brier score is the average squared gap between the stated chance and what happened. 0 is perfect, and always saying 50% gives 0.25. Our model gets 0.033 on the 171 new biopsies.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = load_breast_cancer()
cancer = (d.target == 0).astype(int)
a, b, ya, yb = train_test_split(d.data, cancer, test_size=0.3, stratify=cancer, random_state=0)
chance = make_pipeline(StandardScaler(), LogisticRegression()).fit(a, ya).predict_proba(b)[:, 1]
print("model     :", round(brier_score_loss(yb, chance), 3))
print("always 50%:", round(brier_score_loss(yb, [0.5] * len(yb)), 3))
```

```output
model     : 0.033
always 50%: 0.25
```

**Picture:** Stated chance against what really happened. On the dotted line the model keeps its word.

**Software:** scikit-learn: `CalibrationDisplay`, `CalibratedClassifierCV`. R: `rms`.

**সহজ কথায়:** মডেল যখন বলে "৮০%", তখন ১০০ বারে প্রায় ৮০ বার ঠিক হওয়া উচিত। কোনো মডেল রোগী সাজাতে ভালো হয়েও ভুল শতাংশ বলতে পারে।

**উদাহরণ:** আবহাওয়া অফিস যেদিন যেদিন বলে "৭০% বৃষ্টি", সেই দিনগুলোর ১০০ দিনের ৭০ দিন বৃষ্টি হলে তাদের কথায় ভরসা করা যায়। ব্রায়ার স্কোর ০ মানে নিখুঁত, সবসময় ৫০% বললে ০.২৫, আমাদের মডেল ০.০৩৩।

**ছবিতে:** মডেলের কথা আর আসল ফল। ফোঁটা দাগের ওপর থাকলে কথা ঠিক।

**সফটওয়্যার:** scikit-learn-এর CalibrationDisplay। R-এ rms।

## 37. Explainability · কেন এই উত্তর

**What it is:** Show where the model looked. In the occlusion method you cover one part of the picture at a time and see how much the answer changes. Grad-CAM does something similar for CNNs, much faster.

**Example with data:** Our stand-in "model" is only a rule: the brown share of the picture. Covering a patch changes its answer most where the tissue is brownest. If a real model looked at pen marks or the slide edge, such a map would show it.

```python
import numpy as np
from skimage import data
from skimage.color import rgb2hed

brown = rgb2hed(data.immunohistochemistry())[..., 2] > 0.062
answer = brown.mean()
change = np.zeros((4, 4))
for r in range(4):
    for c in range(4):
        covered = brown.copy()
        covered[r * 128:(r + 1) * 128, c * 128:(c + 1) * 128] = False
        change[r, c] = answer - covered.mean()
print("answer:", round(float(answer), 2))
print("most important patch (row, column):", [int(i) for i in np.unravel_index(change.argmax(), (4, 4))])
```

```output
answer: 0.45
most important patch (row, column): [0, 0]
```

**Picture:** The photo and the map of what mattered. Red areas changed the answer most.

**Software:** pytorch-grad-cam, Captum (PyTorch), SHAP for tables. A pathologist must judge if the areas make sense.

**সহজ কথায়:** মডেল কোথায় তাকিয়ে উত্তর দিল, তা দেখানো। একটা উপায়: ছবির একেক অংশ ঢেকে দেখা উত্তর কতটা বদলায়। Grad-CAM একই ধরনের কাজ করে, CNN-এ, অনেক দ্রুত।

**উদাহরণ:** ছেলে অঙ্কের উত্তর ঠিক দিয়েছে। কিন্তু সে কি অঙ্ক বুঝেছে, নাকি পাশের জনের খাতা দেখেছে? কীভাবে করল জিজ্ঞেস করলেই বোঝা যায়। মডেল টিউমার না দেখে কলমের দাগ দেখলে, এই মানচিত্রে ধরা পড়ে।

**ছবিতে:** ছবি আর গুরুত্বের মানচিত্র। লাল জায়গা ঢাকলে উত্তর সবচেয়ে বদলায়।

**সফটওয়্যার:** pytorch-grad-cam, Captum, টেবিলের জন্য SHAP। জায়গাগুলো ঠিক কি না, বলবেন প্যাথলজিস্ট।

## 38. External validation · অন্য হাসপাতালে পরীক্ষা

**What it is:** A model that is good in one hospital can fail in another, because scanners, stains and patients differ. This is called domain shift. Test on data from a different place before you believe the score.

**Example with data:** We pretend another laboratory's machine measures everything 10% larger. Nothing about the patients changed, yet the score falls from 95.3% to 86.0%, and false alarms jump from 4 to 24.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = load_breast_cancer()
cancer = (d.target == 0).astype(int)
a, b, ya, yb = train_test_split(d.data, cancer, test_size=0.3, stratify=cancer, random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(a, ya)
for name, scale in [("same lab", 1.0), ("other lab", 1.1)]:
    alarms = confusion_matrix(yb, model.predict(b * scale))[0, 1]
    print(f"{name}: {model.score(b * scale, yb):.1%} correct, {alarms} false alarms")
```

```output
same lab: 95.3% correct, 4 false alarms
other lab: 86.0% correct, 24 false alarms
```

**Picture:** The same model and patients, with the measurements of two laboratories.

**Software:** No special tool, only data from another hospital. Report by the TRIPOD+AI and STARD checklists.

**সহজ কথায়:** এক হাসপাতালে ভালো মডেল আরেক হাসপাতালে ব্যর্থ হতে পারে, কারণ স্ক্যানার, রং আর রোগী আলাদা। তাই অন্য জায়গার তথ্যে পরীক্ষা না করে স্কোরে বিশ্বাস করবেন না।

**উদাহরণ:** নিজের বাড়ির চুলায় দারুণ রাঁধেন, অন্যের বাড়ির চুলায় প্রথম দিন ভাত পুড়ে যায়। রাঁধুনি একই, চুলা আলাদা। এখানে মাপ মাত্র ১০% বাড়তেই স্কোর ৯৫.৩% থেকে ৮৬%, ভুল সংকেত ৪ থেকে ২৪।

**ছবিতে:** একই মডেল, একই রোগী, দুই ল্যাবের মাপ।

**সফটওয়্যার:** আলাদা সফটওয়্যার নয়, লাগে অন্য হাসপাতালের তথ্য। TRIPOD+AI ও STARD তালিকা মেনে লিখুন।

## 39. Reproducibility · আবার করলে একই ফল

**What it is:** Another person, or you next year, must get the same result. Save the code, the exact list of cases, the settings, the random seed and the software versions.

**Example with data:** Without a seed the random split differs each time. With the same seed it is the same. A short fingerprint (hash) of the data file proves that nobody changed it.

```python
import hashlib
import numpy as np

pick = lambda seed: np.random.default_rng(seed).permutation(53)[:5].tolist()
print("same seed, same cases:", pick(7) == pick(7))
print("other seed           :", pick(7) == pick(8))
print("data fingerprint     :", hashlib.sha256(b"case,gata3\n001,60\n").hexdigest()[:12])
```

```output
same seed, same cases: True
other seed           : False
data fingerprint     : afd532862da5
```

**Picture:** What to save at each step of the project.

**Software:** Git and GitHub for code, never for patient data. MLflow or DVC for experiments. Docker or conda for software versions.

**সহজ কথায়:** অন্য কেউ, বা পরের বছর আপনি নিজেই, একই ফল পাবেন কি? কোড, কেসের তালিকা, সেটিং, র‍্যান্ডম সিড আর সফটওয়্যারের ভার্সন লিখে রাখুন।

**উদাহরণ:** দাদির আচারের রেসিপি। "আন্দাজমতো লবণ" লিখলে আর কেউ সেই স্বাদ পায় না। মাপ, সময়, রোদের দিন, সব লিখলে নাতনিও একই আচার বানায়।

**ছবিতে:** প্রকল্পের কোন ধাপে কী জমা রাখতে হবে।

**সফটওয়্যার:** কোডের জন্য Git ও GitHub, রোগীর তথ্যের জন্য কখনোই নয়। MLflow, DVC। ভার্সনের জন্য Docker বা conda।

## 40. Safe use in hospital · হাসপাতালে নিরাপদ ব্যবহার

**What it is:** A finished model must fit the doctor's work. It helps, and the pathologist decides. It should say "not sure" instead of guessing, and be watched after launch. Medical software also needs approval from the regulator.

**Example with data:** The rule below answers only when the chance is clearly high or low. Everything between goes to more stains and a second reader. The chances are invented.

```python
def advice(chance_chl):
    if chance_chl >= 0.90:
        return "suggests CHL, pathologist confirms"
    if chance_chl <= 0.10:
        return "suggests NLPHL, pathologist confirms"
    return "not sure: more stains and a second reader"

for chance in [0.96, 0.55, 0.04]:
    print(f"{chance:.0%} -> {advice(chance)}")
```

```output
96% -> suggests CHL, pathologist confirms
55% -> not sure: more stains and a second reader
4% -> suggests NLPHL, pathologist confirms
```

**Picture:** The path from slide to report, with the pathologist at the decision.

**Software:** DICOM and PACS (for example Orthanc) to move images. FastAPI and Docker to serve a model. QuPath to show results to the pathologist.

**সহজ কথায়:** মডেলকে ডাক্তারের কাজের সঙ্গে মানিয়ে চলতে হবে। সে সাহায্য করে, সিদ্ধান্ত নেন প্যাথলজিস্ট। আন্দাজে না বলে "নিশ্চিত নই" বলতে জানতে হবে। চিকিৎসার সফটওয়্যারে সরকারি অনুমোদনও লাগে।

**উদাহরণ:** ভালো কম্পাউন্ডার জানেন কখন নিজে ওষুধ দেবেন আর কখন বলবেন, "ডাক্তার সাহেবকে দেখান।" মডেলও ৯০%-এর বেশি বা ১০%-এর কম হলে মত দেয়, মাঝামাঝি হলে বলে, "নিশ্চিত নই।" সংখ্যাগুলো বানানো।

**ছবিতে:** স্লাইড থেকে রিপোর্ট পর্যন্ত পথ, সিদ্ধান্তের জায়গায় প্যাথলজিস্ট।

**সফটওয়্যার:** ছবি আনা-নেওয়ায় DICOM ও PACS (যেমন Orthanc)। মডেল চালাতে FastAPI ও Docker। ফল দেখাতে QuPath।
