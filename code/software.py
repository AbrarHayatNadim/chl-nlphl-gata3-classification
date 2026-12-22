"""Which software does which part of the work: (step, Bangla, [(tool, link, what to use in it, concept numbers, licence)])."""
SOFTWARE = [
    ("Open and look at slides", "স্লাইড খোলা ও দেখা", [
        ("QuPath", "https://qupath.github.io", "Open the slide, set the image type (H&E or H-DAB), zoom, annotate", [2, 3, 6, 15], "free"),
        ("OpenSlide", "https://openslide.org", "Read one region of a huge slide in Python: read_region", [2, 7], "free"),
        ("ImageJ / Fiji", "https://fiji.sc", "Pixel values, colour deconvolution, threshold, binary cleaning", [1, 4, 8, 9, 10], "free")]),
    ("Clean and prepare", "পরিষ্কার ও প্রস্তুত করা", [
        ("HistoQC", "https://github.com/choosehappy/HistoQC", "Find blur, folds and pen marks on many slides", [6], "free"),
        ("TIAToolbox", "https://github.com/TissueImageAnalytics/tiatoolbox", "Stain normalization, tissue mask, patches", [5, 7, 27], "free"),
        ("Albumentations", "https://albumentations.ai", "Turn, flip and re-colour training patches", [19], "free")]),
    ("Find and measure cells", "কোষ খোঁজা ও মাপা", [
        ("QuPath", "https://qupath.github.io", "Analyze > Cell detection > Positive cell detection: percent positive and H-score", [11, 13, 14], "free"),
        ("CellProfiler", "https://cellprofiler.org", "The same measurement steps on many images", [11, 13], "free"),
        ("scikit-image / OpenCV", "https://scikit-image.org", "Filters, Otsu, morphology, watershed, cell features in code", [1, 4, 8, 9, 10, 11, 13], "free"),
        ("StarDist / Cellpose", "https://www.cellpose.org", "Ready-trained deep models that outline nuclei", [11, 12], "free")]),
    ("Mark the right answers", "সঠিক উত্তর দাগানো", [
        ("CVAT / Label Studio", "https://www.cvat.ai", "Boxes and outlines on ordinary images, several readers", [12, 15], "free and paid"),
        ("3D Slicer / ITK-SNAP", "https://www.slicer.org", "Outlines on CT and MRI", [15, 26], "free")]),
    ("Train models", "মডেল শেখানো", [
        ("scikit-learn", "https://scikit-learn.org", "Logistic regression, forest, patient-level split, cross-validation, scores", [16, 17, 18, 21, 22, 30, 31, 32, 33, 36], "free"),
        ("PyTorch", "https://pytorch.org", "CNN, transfer learning, loss, training loop", [23, 24, 25, 29], "free"),
        ("MONAI / nnU-Net", "https://monai.io", "Medical transforms, U-Net, ready-made medical models", [12, 19, 26], "free"),
        ("CLAM", "https://github.com/mahmoodlab/CLAM", "One diagnosis from thousands of patches", [27], "free, check licence"),
        ("Hugging Face / timm", "https://huggingface.co", "Pathology foundation models such as UNI and Virchow", [25, 28], "check each licence")]),
    ("Prove it", "প্রমাণ করা", [
        ("SPSS", "https://www.ibm.com/products/spss-statistics", "Crosstabs (Fisher, kappa), ROC curve, binary logistic regression", [16, 21, 32, 33, 35], "paid"),
        ("R", "https://www.r-project.org", "fisher.test, pROC, irr, rms", [16, 33, 34, 35, 36], "free"),
        ("Captum / pytorch-grad-cam", "https://captum.ai", "Maps of where the model looked", [37], "free")]),
    ("Keep, repeat, deploy", "জমা রাখা ও ব্যবহার", [
        ("Git and GitHub", "https://github.com", "Code and its history, never patient data", [20, 39], "free"),
        ("MLflow / DVC", "https://mlflow.org", "Settings and scores of every experiment", [39], "free"),
        ("Docker / FastAPI", "https://www.docker.com", "The same software everywhere, and a model that answers requests", [39, 40], "free and paid"),
        ("Orthanc / pydicom", "https://www.orthanc-server.com", "Move and clean medical images in DICOM format", [20, 40], "free")]),
]
