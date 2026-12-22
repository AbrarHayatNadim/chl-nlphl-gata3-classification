# Slides and pixels · স্লাইড ও পিক্সেল

How a glass slide becomes numbers that a computer can work with. Every later step depends on this one.

কাচের স্লাইড কীভাবে সংখ্যায় বদলে যায়, যা নিয়ে কম্পিউটার কাজ করতে পারে। পরের সব ধাপ এর ওপর দাঁড়িয়ে।

## 1. Digital image · ডিজিটাল ছবি

**What it is:** An image is a table of numbers. Each small square, a pixel, holds three numbers from 0 to 255: how much red, green and blue.

**Example with data:** The tissue photo here is 512 pixels high and 512 wide, with 3 colours. That is 786,432 numbers for one small picture. The pixel at row 100, column 200 is brownish: red 165, green 124, blue 80.

```python
from skimage import data

image = data.immunohistochemistry()     # a real stained tissue photo
print("shape:", image.shape)
print("numbers:", image.size)
print("one pixel (R, G, B):", image[100, 200].tolist())
```

```output
shape: (512, 512, 3)
numbers: 786432
one pixel (R, G, B): [165, 124, 80]
```

**Picture:** Left: the tissue. Right: a tiny square of it, with the red value written in each pixel.

**Software:** Python + scikit-image or OpenCV to read images. ImageJ/Fiji to look at pixel values by moving the mouse.

**সহজ কথায়:** ছবি মানে সংখ্যার একটা ছক। প্রতিটা ছোট ঘর, যার নাম পিক্সেল, তাতে থাকে ০ থেকে ২৫৫-এর মধ্যে তিনটা সংখ্যা: লাল, সবুজ আর নীল কতটা।

**উদাহরণ:** নকশিকাঁথার কথা ভাবুন। দূর থেকে ফুল, কাছে গেলে শুধু ছোট ছোট রঙিন ফোঁড়। এই টিস্যুর ছবিতেও তাই: ৫১২ × ৫১২ ঘর, প্রতি ঘরে ৩টা সংখ্যা, মোট ৭,৮৬,৪৩২টা সংখ্যা।

**ছবিতে:** বাঁয়ে টিস্যু। ডানে তার ছোট্ট একটু অংশ, প্রতি পিক্সেলে লাল রঙের মান লেখা।

**সফটওয়্যার:** পাইথনে scikit-image বা OpenCV দিয়ে ছবি পড়া যায়। ImageJ/Fiji-তে মাউস রাখলেই পিক্সেলের মান দেখা যায়।

## 2. Whole-slide image · পুরো স্লাইডের ছবি

**What it is:** A scanner turns a whole glass slide into one gigantic image. It is stored as a pyramid: the full-size picture plus smaller copies, so you can zoom like in a map app.

**Example with data:** At 40x, one pixel is often about 0.25 micrometres. A 15 mm piece of tissue is then 60,000 pixels wide. A square of that size needs about 10.8 GB before compression, too big to open in one go.

```python
tissue_mm = 15
micron_per_pixel = 0.25                       # typical at 40x
side = int(tissue_mm * 1000 / micron_per_pixel)
print("pixels per side:", side)
print("size without compression:", side * side * 3 / 1e9, "GB")
for level in range(4):                        # each level is 4 times smaller
    print("level", level, "->", side // 4 ** level, "pixels wide")
```

```output
pixels per side: 60000
size without compression: 10.8 GB
level 0 -> 60000 pixels wide
level 1 -> 15000 pixels wide
level 2 -> 3750 pixels wide
level 3 -> 937 pixels wide
```

**Picture:** The same tissue at four zoom levels. The computer opens only the level and the corner it needs.

**Software:** QuPath to open and view slides (free). OpenSlide in Python to read one region: `slide.read_region((x, y), level, (512, 512))`.

**সহজ কথায়:** স্ক্যানার পুরো কাচের স্লাইডকে বিশাল একটা ছবি বানায়। ছবিটা রাখা হয় পিরামিডের মতো: আসল বড়টা, সঙ্গে ছোট ছোট কপি, যাতে ম্যাপের মতো জুম করা যায়।

**উদাহরণ:** মোবাইলের ম্যাপে আগে পুরো দেশ দেখেন, তারপর জেলা, তারপর নিজের গলি। ফোন পুরো দেশের সব গলি একসঙ্গে খোলে না। ১৫ মিলিমিটার টিস্যু ৪০x-এ ৬০,০০০ পিক্সেল চওড়া, প্রায় ১০.৮ জিবি। তাই যেটুকু লাগে, সেটুকুই খোলা হয়।

**ছবিতে:** একই টিস্যু চার রকম জুমে। কম্পিউটার শুধু দরকারি স্তর আর কোণাটুকু খোলে।

**সফটওয়্যার:** স্লাইড দেখতে QuPath (বিনামূল্যে)। পাইথনে একটা অংশ পড়তে OpenSlide।

## 3. Stains: H&E and IHC · রং: এইচঅ্যান্ডই ও আইএইচসি

**What it is:** Tissue is almost colourless, so it is dyed. H&E shows shape: nuclei blue-purple, the rest pink. Immunohistochemistry (IHC) uses an antibody to look for one protein, and turns brown where it is found.

**Example with data:** Different lymphomas carry different proteins, so pathologists read a panel, never one marker. In published studies GATA3 is often positive in classic Hodgkin lymphoma (CHL) and negative in nodular lymphocyte-predominant Hodgkin lymphoma (NLPHL). The table shows the usual pattern of the tumour cells; exceptions exist.

```python
panel = {                #  CHL    NLPHL   (usual pattern of tumour cells)
    "CD30":  ("+", "-"),
    "CD15":  ("+", "-"),
    "CD20":  ("-", "+"),
    "GATA3": ("often +", "-"),
}
for marker, (chl, nlphl) in panel.items():
    print(f"{marker:6} CHL: {chl:8} NLPHL: {nlphl}")
```

```output
CD30   CHL: +        NLPHL: -
CD15   CHL: +        NLPHL: -
CD20   CHL: -        NLPHL: +
GATA3  CHL: often +  NLPHL: -
```

**Picture:** A real IHC photo. Brown cells contain the protein that was searched for; blue nuclei are the background stain. This sample is from the colon and shows the protein FHL2, not GATA3.

**Software:** The staining is done in the laboratory. In QuPath, set the image type to Brightfield (H-DAB) for IHC or Brightfield (H&E) first, because the later steps depend on it.

**সহজ কথায়:** টিস্যু প্রায় বর্ণহীন, তাই রং করতে হয়। এইচঅ্যান্ডই দেখায় গঠন: নিউক্লিয়াস নীলচে-বেগুনি, বাকিটা গোলাপি। আইএইচসি একটা অ্যান্টিবডি দিয়ে নির্দিষ্ট একটা প্রোটিন খোঁজে, যেখানে পায় সেখানে বাদামি হয়।

**উদাহরণ:** মেলায় হারানো বাচ্চা খুঁজছেন। শুধু চেহারা দেখে কঠিন, কিন্তু যদি জানেন সে লাল টুপি পরেছে, তাহলে সহজ। আইএইচসি সেই লাল টুপিটাই পরিয়ে দেয়। তবে ডাক্তার একটা চিহ্ন দেখেই রায় দেন না, CD30, CD15, CD20, GATA3 সব মিলিয়ে দেখেন।

**ছবিতে:** আসল আইএইচসি ছবি। বাদামি কোষে খোঁজা প্রোটিনটা আছে, নীল নিউক্লিয়াসে নেই। এই নমুনা কোলনের, প্রোটিন FHL2; এটা GATA3 নয়।

**সফটওয়্যার:** রং করা হয় ল্যাবে। QuPath-এ প্রথমেই ছবির ধরন ঠিক করুন: আইএইচসির জন্য Brightfield (H-DAB)।

## 4. Colour deconvolution · রং আলাদা করা

**What it is:** Two dyes are mixed in one picture. Colour deconvolution works out how much of each dye is in every pixel, giving one image for blue (hematoxylin) and one for brown (DAB).

**Example with data:** In our photo, a brown pixel has a high DAB number and a pale one is near zero. After this step the question "how brown is this cell?" has a number for an answer.

```python
from skimage import data
from skimage.color import rgb2hed

hed = rgb2hed(data.immunohistochemistry())   # H = blue dye, E = eosin, D = brown dye
brown = hed[..., 2]
print("least brown:", round(float(brown.min()), 3))
print("middle     :", round(float(sorted(brown.ravel())[brown.size // 2]), 3))
print("most brown :", round(float(brown.max()), 3))
```

```output
least brown: 0.0
middle     : 0.054
most brown : 1.515
```

**Picture:** The original, then only the blue dye, then only the brown dye.

**Software:** QuPath: Analyze > Preprocessing > Estimate stain vectors. Fiji: Image > Color > Colour Deconvolution. Python: `rgb2hed` in scikit-image.

**সহজ কথায়:** এক ছবিতে দুটো রং মিশে আছে। এই ধাপে প্রতিটা পিক্সেলে কোন রং কতটা, তা আলাদা করা হয়: একটা ছবি শুধু নীলের, একটা শুধু বাদামির।

**উদাহরণ:** দুধ-চায়ে দুধ কতটা আর লিকার কতটা, রং দেখে আন্দাজ করেন। কম্পিউটার সেই আন্দাজটাই হিসাব করে বলে। তখন "এই কোষ কতটা বাদামি?" প্রশ্নের উত্তর হয় একটা সংখ্যা।

**ছবিতে:** আসল ছবি, তারপর শুধু নীল রং, তারপর শুধু বাদামি রং।

**সফটওয়্যার:** QuPath-এ Analyze > Preprocessing > Estimate stain vectors। Fiji-তে Colour Deconvolution। পাইথনে rgb2hed।

## 5. Stain normalization · রঙের সমতা

**What it is:** Two labs stain the same tissue a little differently, and scanners differ too. Normalization shifts the colours of all slides towards one reference so that the model learns disease, not laboratory.

**Example with data:** We make a second "lab" by darkening and tinting the photo. Its average colour moves away from the first. After matching the average and the spread, the two agree again.

```python
import numpy as np
from skimage import data

lab_a = data.immunohistochemistry() / 255.0
lab_b = np.clip(lab_a * [0.95, 0.80, 0.85] - 0.05, 0, 1)      # another lab's colours

def match(image, reference):
    centred = (image - image.mean((0, 1))) / image.std((0, 1))
    return centred * reference.std((0, 1)) + reference.mean((0, 1))

for name, im in [("lab A", lab_a), ("lab B", lab_b), ("B fixed", match(lab_b, lab_a))]:
    print(name, im.mean((0, 1)).round(2).tolist())
```

```output
lab A [0.7, 0.63, 0.56]
lab B [0.61, 0.45, 0.43]
B fixed [0.7, 0.63, 0.56]
```

**Picture:** Lab A, lab B, and lab B after normalization.

**Software:** TIAToolbox (Python) has the well-known Macenko, Reinhard and Vahadane methods ready. torchstain is a lighter choice.

**সহজ কথায়:** একই টিস্যু দুই ল্যাবে রং করলে রং একটু আলাদা হয়, স্ক্যানারও আলাদা। তাই সব স্লাইডের রং একটা নমুনার মতো করে নেওয়া হয়, যাতে মডেল রোগ শেখে, ল্যাব নয়।

**উদাহরণ:** একই মানুষের ছবি এক ঘরে হলুদ বাতিতে, আরেক ঘরে সাদা বাতিতে তুললে গায়ের রং আলাদা দেখায়। মানুষ কিন্তু একজনই। আলোটা সমান করে নিলে আর ভুল হয় না।

**ছবিতে:** ল্যাব ক, ল্যাব খ, আর রং ঠিক করার পর ল্যাব খ।

**সফটওয়্যার:** পাইথনের TIAToolbox-এ Macenko, Reinhard, Vahadane পদ্ধতি তৈরি আছে। torchstain আরও হালকা।

## 6. Quality control · মান যাচাই

**What it is:** Before any analysis, throw out bad areas: blur, folded tissue, air bubbles, pen marks and empty glass. Bad pictures give bad answers however clever the model.

**Example with data:** Sharp pictures have many sudden changes between neighbouring pixels; blurred ones are smooth. The score below falls quickly as we blur the same photo.

```python
from skimage import data, filters
from skimage.color import rgb2gray

gray = rgb2gray(data.immunohistochemistry())
for blur in [0, 1, 3]:
    picture = filters.gaussian(gray, blur) if blur else gray
    print("blur", blur, "-> sharpness", round(filters.laplace(picture).var() * 10000, 1))
```

```output
blur 0 -> sharpness 62.1
blur 1 -> sharpness 7.3
blur 3 -> sharpness 0.2
```

**Picture:** The same area sharp, slightly blurred and very blurred, with the sharpness score.

**Software:** HistoQC checks many slides automatically. In QuPath, look at each slide and draw around the areas to leave out.

**সহজ কথায়:** কাজ শুরুর আগে খারাপ অংশ বাদ দিন: ঝাপসা জায়গা, ভাঁজ, বাতাসের বুদবুদ, কলমের দাগ, খালি কাচ। ছবি খারাপ হলে মডেল যত ভালোই হোক, উত্তর খারাপ আসবে।

**উদাহরণ:** রান্নার আগে চাল বাছেন, কাঁকর ফেলে দেন। না বাছলে রান্না যত ভালোই হোক, দাঁতে কাঁকর পড়বেই। এখানে "স্পষ্টতার নম্বর" দেখে ঝাপসা ছবি বাদ দেওয়া হয়।

**ছবিতে:** একই জায়গা: স্পষ্ট, একটু ঝাপসা, বেশি ঝাপসা, সঙ্গে স্পষ্টতার নম্বর।

**সফটওয়্যার:** HistoQC একসঙ্গে অনেক স্লাইড যাচাই করে। QuPath-এ নিজে দেখে খারাপ অংশ দাগ দিয়ে বাদ দেওয়া যায়।

## 7. Patches · ছোট ছোট টুকরা

**What it is:** A slide is too big for a model, so it is cut into small square tiles called patches, often 224 or 256 pixels wide. Empty ones are dropped.

**Example with data:** Our 512 x 512 photo gives 16 patches of 128 pixels. For each one we measure how much of it is brown, and keep only those with enough stain to be interesting.

```python
from skimage import data
from skimage.color import rgb2hed

brown = rgb2hed(data.immunohistochemistry())[..., 2] > 0.062
size, kept = 128, []
for row in range(0, 512, size):
    for col in range(0, 512, size):
        share = brown[row:row + size, col:col + size].mean()
        if share > 0.5:
            kept.append((row, col, round(float(share), 2)))
print("patches:", (512 // size) ** 2, " kept:", len(kept))
print("first kept:", kept[0])
```

```output
patches: 16  kept: 7
first kept: (0, 0, 0.88)
```

**Picture:** The photo with its grid. Each number is the brown share of that patch; green frames are kept.

**Software:** QuPath: Analyze > Tiles & superpixels, or export tiles by script. Python: OpenSlide with TIAToolbox.

**সহজ কথায়:** পুরো স্লাইড মডেলের জন্য বেশি বড়। তাই চারকোনা ছোট টুকরা করা হয়, নাম প্যাচ, সাধারণত ২২৪ বা ২৫৬ পিক্সেল চওড়া। খালি টুকরা বাদ।

**উদাহরণ:** বড় তরমুজ আস্ত খাওয়া যায় না, ফালি করতে হয়। এই ছবি থেকে হলো ১৬ ফালি। যেসব ফালিতে বাদামি অর্ধেকের বেশি, শুধু সেগুলো রাখা হলো।

**ছবিতে:** ছবির ওপর ঘর কাটা। সংখ্যাটা ওই টুকরার বাদামির ভাগ, সবুজ দাগ দেওয়াগুলো রাখা হয়েছে।

**সফটওয়্যার:** QuPath-এর Tiles & superpixels বা স্ক্রিপ্ট দিয়ে টুকরা রপ্তানি। পাইথনে OpenSlide ও TIAToolbox।
