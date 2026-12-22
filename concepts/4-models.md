# Models · মডেল

From the simplest model to the ones used on whole slides. Start simple: with few patients a small model is often the honest choice.

সবচেয়ে সহজ মডেল থেকে পুরো স্লাইডের মডেল পর্যন্ত। আগে সহজটা দিয়ে শুরু করুন। রোগী কম হলে ছোট মডেলই অনেক সময় সবচেয়ে সৎ পছন্দ।

## 21. Logistic regression · লজিস্টিক রিগ্রেশন

**What it is:** The simplest useful classifier. It gives every feature a weight, adds them up, and turns the sum into a chance between 0 and 1. Doctors can read the weights.

**Example with data:** Real data: 569 breast biopsies, each with 30 measurements of the nuclei, 212 of them cancer. Trained on 70% and tested on the rest, this simple model gets 95% right. A fancier model must beat this first.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = load_breast_cancer()
cancer = (d.target == 0).astype(int)
train_x, test_x, train_y, test_y = train_test_split(
    d.data, cancer, test_size=0.3, stratify=cancer, random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(train_x, train_y)
print("test cases:", len(test_y))
print(f"correct: {model.score(test_x, test_y):.1%}")
```

```output
test cases: 171
correct: 95.3%
```

**Picture:** One measurement (nucleus size) against the chance of cancer. The S-shaped curve is the model.

**Software:** scikit-learn, R `glm`, or SPSS: Analyze > Regression > Binary Logistic.

**সহজ কথায়:** সবচেয়ে সহজ কাজের মডেল। প্রতিটা বৈশিষ্ট্যের একটা ওজন থাকে, সব যোগ করে ০ থেকে ১-এর মধ্যে একটা সম্ভাবনা দেয়। ওজনগুলো ডাক্তার পড়ে বুঝতে পারেন।

**উদাহরণ:** মা কপালে হাত দিয়ে, কাশি শুনে, চোখ দেখে বলেন জ্বর কি না। প্রতিটা লক্ষণের আলাদা গুরুত্ব। আসল তথ্যে, ৫৬৯টা স্তন বায়োপসিতে, এই সহজ মডেলই ৯৫% ঠিক বলে।

**ছবিতে:** নিউক্লিয়াসের আকার আর ক্যান্সারের সম্ভাবনা। S আকারের রেখাটাই মডেল।

**সফটওয়্যার:** scikit-learn, R-এর glm, SPSS-এ Analyze > Regression > Binary Logistic।

## 22. Decision tree and random forest · সিদ্ধান্ত গাছ ও র‍্যান্ডম ফরেস্ট

**What it is:** A decision tree asks yes/no questions one after another. A random forest grows hundreds of slightly different trees and lets them vote, which is steadier than one tree.

**Example with data:** On the same 569 biopsies, one full tree gets 90.6% right on new cases. The forest of 100 trees gets 93.6%.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

d = load_breast_cancer()
cancer = (d.target == 0).astype(int)
a, b, ya, yb = train_test_split(d.data, cancer, test_size=0.3, stratify=cancer, random_state=0)
for name, model in [("one tree", DecisionTreeClassifier(random_state=0)),
                    ("forest", RandomForestClassifier(random_state=0))]:
    print(f"{name}: {model.fit(a, ya).score(b, yb):.1%}")
```

```output
one tree: 90.6%
forest: 93.6%
```

**Picture:** The first questions of a small tree, learned from the real data.

**Software:** scikit-learn, XGBoost, LightGBM. QuPath has a random forest inside: Classify > Object classification > Train object classifier.

**সহজ কথায়:** সিদ্ধান্ত গাছ একটার পর একটা হ্যাঁ-না প্রশ্ন করে। র‍্যান্ডম ফরেস্টে একটু আলাদা আলাদা শত শত গাছ ভোট দেয়, তাই একটার চেয়ে বেশি ভরসার।

**উদাহরণ:** জমির আলে সমস্যা হলে এক মুরুব্বির কথায় ভুল হতে পারে, কিন্তু পুরো গ্রামের সালিশে দশজন মিলে বললে ভুল কম হয়। একটা গাছ ৯০.৬% ঠিক, ১০০ গাছের জঙ্গল ৯৩.৬%।

**ছবিতে:** আসল তথ্য থেকে শেখা ছোট একটা গাছের প্রথম কয়েকটা প্রশ্ন।

**সফটওয়্যার:** scikit-learn, XGBoost, LightGBM। QuPath-এর ভেতরেও আছে: Train object classifier।

## 23. Neural network · নিউরাল নেটওয়ার্ক

**What it is:** Many small calculators, called neurons, in layers. Each one multiplies its inputs by weights, adds them, and passes the result on only if it is positive (this rule is called ReLU).

**Example with data:** A neuron gets size 2, brownness 3 and roundness 1. With weights 0.5, 1 and -2 and a starting value of -1, it sends on 1.

```python
import numpy as np

inputs = np.array([2, 3, 1])             # size, brownness, roundness
weights = np.array([0.5, 1.0, -2.0])     # learned from examples
bias = -1.0
total = inputs @ weights + bias
print("sum:", total)
print("sent on (ReLU):", max(0.0, total))
```

```output
sum: 1.0
sent on (ReLU): 1.0
```

**Picture:** A small network: three inputs, one hidden layer, one answer.

**Software:** PyTorch, TensorFlow/Keras, or scikit-learn `MLPClassifier` for small tables.

**সহজ কথায়:** স্তরে স্তরে সাজানো অনেকগুলো ছোট ক্যালকুলেটর, নাম নিউরন। প্রতিটা নিজের তথ্যগুলোকে ওজন দিয়ে গুণ করে, যোগ করে, আর ফল ধনাত্মক হলে তবেই সামনে পাঠায়।

**উদাহরণ:** গ্রামের খবর। প্রথমজন শুনে যেটা জরুরি মনে করেন সেটা পরের জনকে বলেন, তিনি আবার বেছে বলেন তাঁর পরের জনকে। কাকে কতটা বিশ্বাস করবেন, সেটাই ওজন। এখানে ২, ৩, ১ থেকে হিসাব করে নিউরন পাঠাল ১।

**ছবিতে:** ছোট একটা নেটওয়ার্ক: তিনটা তথ্য, মাঝের স্তর, একটা উত্তর।

**সফটওয়্যার:** PyTorch, TensorFlow/Keras, ছোট টেবিলের জন্য scikit-learn-এর MLPClassifier।

## 24. CNN · সিএনএন

**What it is:** A convolutional neural network is built for pictures. It learns its own filters (concept 8). Early layers see edges, later layers see nuclei and patterns. Pooling shrinks the picture between layers.

**Example with data:** The code is a small CNN for patches of 128 x 128. After three rounds of pooling the picture is 16 x 16, but with 64 different "views" of the tissue. The last layer gives two scores, one for CHL and one for NLPHL.

```pytorch
import torch
from torch import nn

model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 128 -> 64
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 64 -> 32
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32 -> 16
    nn.AdaptiveAvgPool2d(1), nn.Flatten(),
    nn.Linear(64, 2),                                              # CHL, NLPHL
)
patches = torch.randn(8, 3, 128, 128)      # 8 colour patches
print(model(patches).shape)                # expected: torch.Size([8, 2])
```

**Picture:** What happens to the tissue inside: filtered, shrunk, filtered again. These filters are ready-made examples, not learned ones.

**Software:** PyTorch or TensorFlow/Keras on a graphics card. Google Colab gives limited free access to one.

**সহজ কথায়:** ছবির জন্য বানানো নিউরাল নেটওয়ার্ক। নিজের ফিল্টার নিজেই শেখে। প্রথম স্তর দেখে কিনারা, পরের স্তর দেখে নিউক্লিয়াস, তারপর বড় নকশা। মাঝে মাঝে ছবি ছোট করে নেয়, নাম পুলিং।

**উদাহরণ:** বাচ্চা প্রথমে দাগ চেনে, তারপর অক্ষর, তারপর শব্দ, শেষে পুরো গল্প। CNN-ও তাই: দাগ, তারপর কোষ, তারপর রোগের নকশা। ১২৮ পিক্সেলের ছবি ছোট হতে হতে ১৬, কিন্তু একই টিস্যুর ৬৪ রকম রূপ।

**ছবিতে:** ভেতরে টিস্যুর কী হয়: ফিল্টার, ছোট করা, আবার ফিল্টার। ফিল্টারগুলো উদাহরণের জন্য তৈরি, শেখা নয়।

**সফটওয়্যার:** PyTorch বা TensorFlow/Keras, গ্রাফিক্স কার্ডসহ। Google Colab-এ সীমিত সময় বিনামূল্যে পাওয়া যায়।

## 25. Transfer learning · শেখা বিদ্যা কাজে লাগানো

**What it is:** Start with a network that has already learned from a huge set of pictures, keep most of it, and train only the last part on your own few cases.

**Example with data:** ResNet-18 has about 11 million weights, learned from over a million ordinary photos. We freeze them and train a new last layer with only 1,026 weights. That suits a small study far better than starting from zero.

```pytorch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

model = resnet18(weights=ResNet18_Weights.DEFAULT)   # already trained
for weight in model.parameters():
    weight.requires_grad = False                     # keep what it knows
model.fc = nn.Linear(512, 2)                         # new last layer: CHL, NLPHL
print(sum(w.numel() for w in model.parameters() if w.requires_grad))   # 512*2 + 2 = 1026
```

**Picture:** The frozen part in grey and the small new part in orange.

**Software:** torchvision and timm for general models. MONAI Model Zoo for medical ones. Hugging Face for pathology models.

**সহজ কথায়:** যে নেটওয়ার্ক আগেই লাখ লাখ ছবি দেখে শিখেছে, সেটা নিয়ে শুরু করা। বেশিরভাগটা যেমন আছে রেখে শুধু শেষ অংশটা নিজের অল্প কয়েকটা কেস দিয়ে শেখানো।

**উদাহরণ:** যিনি বিশ বছর রান্না করেন, তাঁকে নতুন একটা পদ শেখাতে এক দিন লাগে। যিনি কোনোদিন চুলা জ্বালাননি, তাঁর লাগবে মাস। ১ কোটির বেশি ওজন আগেই শেখা, নতুন শিখতে হবে মাত্র ১,০২৬টা।

**ছবিতে:** ধূসর অংশ আগের শেখা, কমলা ছোট অংশটা নতুন।

**সফটওয়্যার:** torchvision, timm। চিকিৎসার জন্য MONAI Model Zoo। প্যাথলজির মডেল Hugging Face-এ।

## 26. U-Net · ইউ-নেট

**What it is:** A network that answers for every pixel, so it draws masks. It first shrinks the picture to understand it, then grows it back to full size. Bridges carry fine details across, so that outlines stay sharp.

**Example with data:** A 256 x 256 patch goes down to 16 x 16 and back up. The answer is again 256 x 256: tumour cell or not, for 65,536 pixels.

```pytorch
import torch
from monai.networks.nets import UNet

model = UNet(spatial_dims=2, in_channels=3, out_channels=2,
             channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2)
patch = torch.randn(1, 3, 256, 256)
print(model(patch).shape)        # expected: (1, 2, 256, 256), an answer for every pixel
```

**Picture:** The U shape, with the bridges between the two sides.

**Software:** nnU-Net sets itself up for your data. MONAI for building your own. Results can be opened in QuPath or 3D Slicer.

**সহজ কথায়:** এই নেটওয়ার্ক প্রতিটা পিক্সেলের উত্তর দেয়, তাই কোষের সীমানা আঁকতে পারে। আগে ছবি ছোট করে মূল কথাটা বোঝে, তারপর আবার বড় করে। মাঝের সেতু দিয়ে খুঁটিনাটি পার হয়, তাই কিনারা স্পষ্ট থাকে।

**উদাহরণ:** দর্জি আগে দূর থেকে পুরো মানুষটা দেখেন, তারপর কাছে এসে ফিতা দিয়ে মাপেন। দূরের দেখা আর কাছের মাপ, দুটো মিলিয়ে জামা কাটেন। ২৫৬ × ২৫৬ টুকরায় উত্তর আসে ৬৫,৫৩৬টা, প্রতি পিক্সেলে একটা।

**ছবিতে:** U আকার, দুই পাশের মাঝে সেতু।

**সফটওয়্যার:** nnU-Net নিজেই নিজেকে সাজিয়ে নেয়। নিজে বানাতে MONAI। ফল দেখা যায় QuPath বা 3D Slicer-এ।

## 27. Multiple instance learning · অনেক টুকরা, এক উত্তর

**What it is:** We know the diagnosis of the whole slide but not of each patch. Multiple instance learning (MIL) treats the slide as a bag of patches, gives each patch an importance (attention), and makes one decision for the bag.

**Example with data:** Four patches have attention scores 0, 0, 3 and 1. Turned into shares, patch 3 gets 81%. The slide score is the weighted average, 0.77, although most patches look harmless. This matters in Hodgkin lymphoma, where tumour cells are few.

```python
import numpy as np

attention = np.array([0.0, 0.0, 3.0, 1.0])       # how interesting is each patch?
patch_score = np.array([0.1, 0.2, 0.9, 0.3])     # how suspicious is each patch?
share = np.exp(attention) / np.exp(attention).sum()
print("shares:", share.round(2).tolist())
print("slide score:", round(float(share @ patch_score), 2))
print("plain average:", round(float(patch_score.mean()), 2))
```

```output
shares: [0.04, 0.04, 0.81, 0.11]
slide score: 0.77
plain average: 0.38
```

**Picture:** The patches of the photo, brighter where a simple rule (brown share) gives more attention.

**Software:** CLAM and TIAToolbox for whole slides. Slideflow for a full pipeline.

**সহজ কথায়:** পুরো স্লাইডের রোগ জানি, কিন্তু কোন টুকরায় কী আছে জানি না। MIL স্লাইডকে টুকরার একটা থলে ভাবে, কোন টুকরা কত জরুরি তা ঠিক করে, তারপর পুরো থলের একটা উত্তর দেয়।

**উদাহরণ:** এক ঝুড়ি আমের একটা পচা হলে পুরো ঝুড়ি থেকেই গন্ধ আসে। ভালো আমগুলোর গড় করলে পচাটা ধরা পড়ে না, নাক সোজা ওটার দিকেই যায়। হজকিন লিম্ফোমায় টিউমার কোষ অল্প, তাই এই "নাক", মানে অ্যাটেনশন, খুব কাজের।

**ছবিতে:** ছবির টুকরাগুলো; যেটা বেশি উজ্জ্বল সেটায় মনোযোগ বেশি (এখানে সহজ নিয়ম: বাদামির ভাগ)।

**সফটওয়্যার:** CLAM ও TIAToolbox। পুরো কাজের জন্য Slideflow।

## 28. Vision transformer and foundation models · ভিশন ট্রান্সফরমার ও ফাউন্ডেশন মডেল

**What it is:** A vision transformer cuts a patch into small squares and lets every square look at every other one. Foundation models are huge transformers trained on very many slides without labels. You use them to turn a patch into a list of numbers, then train a small model on top.

**Example with data:** A 224 x 224 patch with squares of 16 pixels becomes 196 squares. Well-known pathology models include UNI, CONCH, Virchow and Prov-GigaPath. UNI was trained on more than 100,000 slides.

```python
patch, square = 224, 16
squares = (patch // square) ** 2
print("squares:", squares)
print("pairs that look at each other:", squares ** 2)
cases, numbers_per_case = 53, 1024          # one summary of 1024 numbers for each case
print("table for a small model:", (cases, numbers_per_case))
```

```output
squares: 196
pairs that look at each other: 38416
table for a small model: (53, 1024)
```

**Picture:** One patch cut into squares, with lines from one square to others it may look at.

**Software:** Hugging Face and timm. Several of these models need an access request and allow research use only, so read the licence.

**সহজ কথায়:** ভিশন ট্রান্সফরমার ছবিকে ছোট ছোট চারকোনায় কাটে, আর প্রতিটা চারকোনা বাকি সবগুলোর দিকে তাকায়। ফাউন্ডেশন মডেল হলো খুব বড় ট্রান্সফরমার, যা লেবেল ছাড়াই অসংখ্য স্লাইড দেখে শিখেছে। আপনি তার শেখাটা নিয়ে ওপরে ছোট একটা মডেল বসান।

**উদাহরণ:** ধাঁধার টুকরা মেলানোর সময় একটা টুকরা হাতে নিয়ে বাকি সবগুলোর সঙ্গে মিলিয়ে দেখেন। এখানে ১৯৬টা টুকরা, প্রত্যেকে সবার সঙ্গে মিলিয়ে দেখে। আর ফাউন্ডেশন মডেল হলো এমন একজন, যিনি লাখো ধাঁধা আগেই মিলিয়েছেন।

**ছবিতে:** একটা টুকরা ছোট চারকোনায় কাটা, একটা থেকে অন্যগুলোর দিকে দাগ।

**সফটওয়্যার:** Hugging Face ও timm। কয়েকটা মডেলে অনুমতি লাগে, আর শুধু গবেষণার জন্য; লাইসেন্স পড়ে নিন।
