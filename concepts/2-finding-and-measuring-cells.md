# Finding and measuring cells · কোষ খোঁজা ও মাপা

Classic image processing: from a stained picture to a count of cells and a score a pathologist can check. No deep learning needed yet.

রঙিন ছবি থেকে কোষ গোনা আর এমন একটা স্কোর বের করা, যা প্যাথলজিস্ট মিলিয়ে দেখতে পারেন। এখনো ডিপ লার্নিং লাগছে না।

## 8. Convolution · কনভোলিউশন

**What it is:** Slide a small table of numbers, a filter, over the image. At each place multiply and add. Different filters blur, sharpen or find edges.

**Example with data:** The row below is dark (10) and then bright (90). The filter [-1, 0, 1] gives a big number exactly where dark meets bright, and zero elsewhere.

```python
import numpy as np

row = np.array([10, 10, 10, 90, 90, 90])
edge_filter = [-1, 0, 1]
print([int(np.dot(row[i:i + 3], edge_filter)) for i in range(4)])
```

```output
[0, 80, 80, 0]
```

**Picture:** The tissue, a blurring filter and an edge filter. A CNN (concept 24) learns its own filters instead of using ready-made ones.

**Software:** OpenCV `filter2D`, scikit-image `filters`, Fiji: Process > Filters > Convolve.

**সহজ কথায়:** সংখ্যার ছোট একটা ছক, নাম ফিল্টার, ছবির ওপর দিয়ে সরানো হয়। প্রতি জায়গায় গুণ আর যোগ। একেক ফিল্টারের একেক কাজ: ঝাপসা করা, স্পষ্ট করা, কিনারা খোঁজা।

**উদাহরণ:** অন্ধকারে দেয়ালে হাত বুলিয়ে সুইচ খোঁজেন। সমান জায়গায় কিছু টের পান না, যেখানে উঁচু হয় সেখানেই হাত থামে। ফিল্টারও ঠিক তাই করে: অন্ধকার থেকে আলো শুরু হলেই বড় সংখ্যা দেয়।

**ছবিতে:** টিস্যু, ঝাপসা করার ফিল্টার আর কিনারা খোঁজার ফিল্টার। CNN নিজের ফিল্টার নিজেই শিখে নেয়।

**সফটওয়্যার:** OpenCV-র filter2D, scikit-image-এর filters, Fiji-তে Process > Filters > Convolve।

## 9. Thresholding · থ্রেশহোল্ড

**What it is:** Choose a cut-off. Everything above it is "stained", everything below is "not". Otsu's method finds a good cut-off by itself, by splitting the values into two groups that are as separate as possible.

**Example with data:** Otsu picks about 0.062 on the brown channel of our photo. With that cut-off, 45% of the area counts as brown.

```python
from skimage import data
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu

brown = rgb2hed(data.immunohistochemistry())[..., 2]
cut = threshold_otsu(brown)
print("cut-off:", round(float(cut), 3))
print(f"brown area: {(brown > cut).mean():.0%}")
```

```output
cut-off: 0.062
brown area: 45%
```

**Picture:** All the brown values with the cut-off line, and the mask it gives.

**Software:** QuPath: Classify > Pixel classification > Create thresholder. Fiji: Image > Adjust > Threshold. Python: `threshold_otsu`.

**সহজ কথায়:** একটা সীমা ঠিক করা। তার ওপরে হলে "রং লেগেছে", নিচে হলে "লাগেনি"। Otsu পদ্ধতি নিজেই ভালো একটা সীমা খুঁজে নেয়, যাতে দুই দল যত দূর সম্ভব আলাদা থাকে।

**উদাহরণ:** পরীক্ষায় পাস নম্বর ৩৩। ৩৩ বা বেশি পেলে পাস, কম হলে ফেল। এখানে "পাস নম্বর" প্রায় ০.০৬২, আর ছবির ৪৫% জায়গা "পাস", মানে বাদামি।

**ছবিতে:** সব বাদামি মানের চিত্র, সীমার দাগ, আর তাতে পাওয়া ছবি।

**সফটওয়্যার:** QuPath-এর Create thresholder, Fiji-র Image > Adjust > Threshold, পাইথনে threshold_otsu।

## 10. Morphology · মরফোলজি

**What it is:** Cleaning a black-and-white mask by shape. Opening removes tiny specks. Closing fills small holes and gaps.

**Example with data:** The mask below has one real cell of 9 pixels and one speck of dust. After opening, only the cell is left.

```python
import numpy as np
from scipy.ndimage import binary_opening, label

mask = np.zeros((7, 9), int)
mask[2:5, 1:4] = 1        # a cell, 3 x 3 pixels
mask[3, 7] = 1            # a speck of dust
clean = binary_opening(mask, np.ones((3, 3)))
print("before:", label(mask)[1], "objects,", mask.sum(), "pixels")
print("after :", label(clean)[1], "object,", clean.sum(), "pixels")
```

```output
before: 2 objects, 10 pixels
after : 1 object, 9 pixels
```

**Picture:** The threshold mask before and after cleaning.

**Software:** scikit-image `morphology`, OpenCV `morphologyEx`, Fiji: Process > Binary > Open / Close / Fill Holes.

**সহজ কথায়:** সাদা-কালো ছবিকে আকার দেখে পরিষ্কার করা। "ওপেনিং" ছোট ছোট দানা মুছে দেয়। "ক্লোজিং" ছোট ফুটো ভরাট করে।

**উদাহরণ:** চালুনিতে আটা চালা। ময়লার ছোট দানা একদিকে, ভালোটা আরেকদিকে। এখানেও ৯ পিক্সেলের কোষ থেকে গেল, ১ পিক্সেলের ধুলা চলে গেল।

**ছবিতে:** পরিষ্কারের আগে আর পরে।

**সফটওয়্যার:** scikit-image-এর morphology, OpenCV-র morphologyEx, Fiji-তে Process > Binary।

## 11. Cell segmentation · কোষ আলাদা করা

**What it is:** Give every single nucleus its own outline and number. The hard part is cells that touch. The watershed method finds the middle of each and lets the areas grow until they meet.

**Example with data:** A simple mask of our photo has 132 blobs, because touching nuclei are stuck together. Watershed splits them into 250.

```python
from scipy import ndimage as ndi
from skimage import data, filters, measure, morphology, segmentation
from skimage.color import rgb2hed
from skimage.feature import peak_local_max

blue = filters.gaussian(rgb2hed(data.immunohistochemistry())[..., 0], 1.5)
mask = morphology.remove_small_objects(blue > filters.threshold_otsu(blue), max_size=40)
mask = ndi.binary_fill_holes(mask)
print("blobs:", measure.label(mask).max())

depth = ndi.distance_transform_edt(mask)                   # how far from the edge
tops = peak_local_max(filters.gaussian(depth, 1), min_distance=6, labels=measure.label(mask))
seeds = measure.label(mask) * 0
seeds[tuple(tops.T)] = range(1, len(tops) + 1)
nuclei = segmentation.watershed(-depth, seeds, mask=mask)
print("after watershed:", nuclei.max())
```

```output
blobs: 132
after watershed: 250
```

**Picture:** Outlines before and after the split. This is a quick method, not perfect: some outlines cover more than one nucleus.

**Software:** QuPath: Analyze > Cell detection. Ready-trained deep models: StarDist, Cellpose, HoVer-Net. CellProfiler for many images.

**সহজ কথায়:** প্রতিটা নিউক্লিয়াসকে আলাদা দাগ আর নম্বর দেওয়া। কঠিন হলো গায়ে গায়ে লাগা কোষ। ওয়াটারশেড পদ্ধতি প্রতিটার মাঝখানটা খুঁজে সেখান থেকে বাড়তে দেয়, যতক্ষণ না পাশেরটার সঙ্গে মেলে।

**উদাহরণ:** ভেজা উঠানে কয়েকটা গর্ত, বৃষ্টির পানি জমছে। প্রতিটা গর্তের পানি আলাদা, দুটো যেখানে মিলতে চায় সেখানে একটা আল দিয়ে দিন। এভাবে ১৩২টা দলা থেকে পাওয়া গেল ২৫০টা আলাদা কোষ।

**ছবিতে:** আলাদা করার আগে ও পরে দাগ। এটা দ্রুত পদ্ধতি, নিখুঁত নয়।

**সফটওয়্যার:** QuPath-এর Cell detection। তৈরি ডিপ মডেল: StarDist, Cellpose, HoVer-Net। অনেক ছবির জন্য CellProfiler।

## 12. Classify, detect, segment · শ্রেণি, অবস্থান, সীমানা

**What it is:** Three different questions. Classification: what is in this picture? Detection (often called recognition): where is it, with a box? Segmentation: exactly which pixels? Boxes and masks are judged by IoU, the overlap divided by the total area covered.

**Example with data:** The true box and the model's box are both 10 x 10, but shifted by 2. They share 80 pixels and cover 120 together, so IoU is 0.67. Above 0.5 is often counted as found.

```python
import numpy as np

true, guess = np.zeros((20, 20), bool), np.zeros((20, 20), bool)
true[5:15, 5:15] = True
guess[5:15, 7:17] = True
print("shared:", (true & guess).sum(), " together:", (true | guess).sum())
print("IoU:", round((true & guess).sum() / (true | guess).sum(), 2))
```

```output
shared: 80  together: 120
IoU: 0.67
```

**Picture:** The same tissue answered in three ways: one label, boxes, outlines.

**Software:** Classification: PyTorch, MONAI. Detection: Ultralytics YOLO, Detectron2. Segmentation: nnU-Net, MONAI, QuPath.

**সহজ কথায়:** তিনটা আলাদা প্রশ্ন। ক্লাসিফিকেশন: ছবিতে কী আছে? ডিটেকশন: কোথায় আছে, চারকোনা দাগে? সেগমেন্টেশন: ঠিক কোন কোন পিক্সেলে? দাগ কতটা মিলল, তা মাপা হয় IoU দিয়ে।

**উদাহরণ:** বাগানের ছবি। "এখানে আম আছে" হলো ক্লাসিফিকেশন। "আম তিনটা, এই এই জায়গায়" হলো ডিটেকশন। প্রতিটা আমের কিনারা ধরে রং করা হলো সেগমেন্টেশন। দুটো দাগের মিল ৮০, মোট ১২০, তাই IoU ০.৬৭।

**ছবিতে:** একই টিস্যু, তিন রকম উত্তর: একটা নাম, চারকোনা দাগ, আর কিনারা।

**সফটওয়্যার:** ক্লাসিফিকেশনে PyTorch, MONAI। ডিটেকশনে YOLO, Detectron2। সেগমেন্টেশনে nnU-Net, MONAI, QuPath।

## 13. Feature extraction · বৈশিষ্ট্য বের করা

**What it is:** Turn each cell into a row of a table: size, roundness, darkness. Ordinary statistics and simple models can work on such a table.

**Example with data:** Three drawn cells below. One is far larger and longer than the other two. In Hodgkin lymphoma the tumour cells are much larger than the lymphocytes around them, so size is a useful column.

```python
import numpy as np
from skimage.draw import ellipse
from skimage.measure import label, regionprops

picture = np.zeros((60, 120), int)
for row, col, a, b in [(30, 20, 8, 8), (30, 50, 8, 7), (30, 90, 12, 24)]:
    picture[ellipse(row, col, a, b)] = 1
for cell in regionprops(label(picture)):
    print("cell", cell.label, "area", int(cell.area), "eccentricity", round(cell.eccentricity, 2))
```

```output
cell 1 area 889 eccentricity 0.87
cell 2 area 193 eccentricity 0.0
cell 3 area 171 eccentricity 0.49
```

**Picture:** Every nucleus found in concept 11 as one dot: its size and how brown it is.

**Software:** QuPath: Measure > Show detection measurements, then export to CSV. CellProfiler. PyRadiomics for CT and MRI.

**সহজ কথায়:** প্রতিটা কোষকে টেবিলের একটা সারি বানানো: কত বড়, কত গোল, কত গাঢ়। এমন টেবিল নিয়ে সাধারণ পরিসংখ্যান আর সহজ মডেলই কাজ করতে পারে।

**উদাহরণ:** মাছের বাজারে মাছ বাছেন ওজন, লম্বা আর কানকোর রং দেখে। তিনটা তথ্যেই বোঝা যায় মাছটা কেমন। কোষের বেলায়ও আকার, গোলত্ব আর রং লেখা হয়। হজকিন লিম্ফোমায় টিউমার কোষ আশপাশের কোষের চেয়ে অনেক বড়, তাই আকার জরুরি।

**ছবিতে:** ১১ নম্বরে পাওয়া প্রতিটা নিউক্লিয়াস একটা বিন্দু: আকার আর বাদামি ভাব।

**সফটওয়্যার:** QuPath-এর Show detection measurements থেকে CSV। CellProfiler। সিটি ও এমআরআই-এর জন্য PyRadiomics।

## 14. IHC scoring: percent positive and H-score · আইএইচসি স্কোর

**What it is:** Turning brown cells into one number per case. Percent positive counts stained cells. The H-score also counts strength: 1 x % weak + 2 x % medium + 3 x % strong, from 0 to 300.

**Example with data:** Of 100 tumour cells, 40 are negative, 20 weak, 25 medium and 15 strong. So 60% are positive and the H-score is 20 + 50 + 45 = 115. These counts are invented for practice.

```python
negative, weak, medium, strong = 40, 20, 25, 15      # practice numbers
total = negative + weak + medium + strong
print("percent positive:", 100 * (weak + medium + strong) / total)
print("H-score:", 100 * (1 * weak + 2 * medium + 3 * strong) / total)
```

```output
percent positive: 60.0
H-score: 115.0
```

**Picture:** The 100 practice cells coloured by strength, and how the H-score adds up.

**Software:** QuPath: Analyze > Cell detection > Positive cell detection, with three thresholds for weak, medium and strong. For GATA3 choose the nucleus as the score compartment, because the protein sits in the nucleus. Only tumour cells should be counted: normal T cells also carry GATA3.

**সহজ কথায়:** বাদামি কোষগুলোকে প্রতি রোগীর জন্য একটা সংখ্যায় আনা। শতাংশ বলে কয়টা কোষে রং লেগেছে। H-score রঙের জোরও ধরে: ১ × হালকা% + ২ × মাঝারি% + ৩ × গাঢ়%, মোট ০ থেকে ৩০০।

**উদাহরণ:** ১০০ জনের ক্লাসে ৪০ জন কিছু পারেনি, ২০ জন একটু, ২৫ জন মোটামুটি, ১৫ জন খুব ভালো। "কতজন পেরেছে?" ৬০ জন। কিন্তু কে কতটা ভালো, সেটা ধরলে নম্বর ২০ + ৫০ + ৪৫ = ১১৫। সংখ্যাগুলো অনুশীলনের জন্য বানানো।

**ছবিতে:** অনুশীলনের ১০০ কোষ, রঙের জোর অনুযায়ী, আর H-score কীভাবে হলো।

**সফটওয়্যার:** QuPath-এর Positive cell detection, তিনটা সীমা দিয়ে। GATA3 থাকে নিউক্লিয়াসে, তাই নিউক্লিয়াস বেছে নিন। শুধু টিউমার কোষ গুনবেন, কারণ স্বাভাবিক টি-কোষেও GATA3 থাকে।
