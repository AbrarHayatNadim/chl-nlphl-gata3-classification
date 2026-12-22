# CHL vs. NLPHL: an AI virtual marker for Hodgkin lymphoma

Can GATA3 staining, and later the slide image itself, separate classic Hodgkin lymphoma (CHL) from nodular lymphocyte-predominant Hodgkin lymphoma (NLPHL)? The study covers 53 cases at the Department of Pathology, Bangladesh Medical University.

**[Open the project page](https://abrarhayatnadim.github.io/research/chl-nlphl/)**

## Part 1: Concepts (English and বাংলা)

40 ideas a medical image and machine learning engineer must know, each with a picture, an example with data, code and the software that does it.

1. [Slides and pixels · স্লাইড ও পিক্সেল](concepts/1-slides-and-pixels.md)
2. [Finding and measuring cells · কোষ খোঁজা ও মাপা](concepts/2-finding-and-measuring-cells.md)
3. [Data you can trust · ভরসা করার মতো তথ্য](concepts/3-data-you-can-trust.md)
4. [Models · মডেল](concepts/4-models.md)
5. [Training, proof and real use · শেখানো, প্রমাণ ও ব্যবহার](concepts/5-training-proof-and-use.md)

[Which software does what](https://abrarhayatnadim.github.io/research/chl-nlphl/concepts/software/)

## Part 2: Study data

No study results or patient data are published yet. [data/README.md](data/README.md) explains what may be added and what must stay private.

## Run it

```bash
pip install -r requirements.txt
python3 code/run_examples.py       # runs the 37 Python examples and compares the results
python3 code/figures.py            # draws the 40 pictures
python3 code/build_site.py OUT     # builds the web pages; the folder OUT is replaced
```

Three examples (CNN, transfer learning, U-Net) need PyTorch and MONAI. They are shown for their syntax and were not run here.

## Sources of the examples

- Tissue photo: immunohistochemistry sample in scikit-image (colon, FHL2 protein), Center for Microscopy and Molecular Imaging. It is not from the study.
- Tables: Breast Cancer Wisconsin (Diagnostic) data in scikit-learn.
- GATA3 counts in concepts 32, 34 and 35: [Rashad et al., 2022](https://journals.ekb.eg/article_255879_a58396d9e4c40b912624c58b73b473ba.pdf).

For learning and research only, not for diagnosis.
