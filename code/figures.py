"""Draws the picture for each of the 40 concepts into img/.

Tissue: the immunohistochemistry sample in scikit-image (colon, FHL2 protein; CMMI, no known copyright restrictions).
Tables: the Breast Cancer Wisconsin (Diagnostic) data in scikit-learn. GATA3 counts: Rashad et al. 2022 (published).
No patient data from the CHL/NLPHL study is used. Run: python3 code/figures.py [number ...]
"""
import io
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import binomtest
from skimage import data, filters, measure, morphology, segmentation
from skimage.color import rgb2gray, rgb2hed
from skimage.feature import peak_local_max
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "img"
BLUE, ORANGE, GREEN, RED, GREY, INK, PALE = "#1f5f8b", "#d9673a", "#2f7d5b", "#b0312a", "#8492a2", "#16202e", "#e8f0f7"
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY})
IHC = data.immunohistochemistry()
HED = rgb2hed(IHC)
BROWN = HED[..., 2]
MASK = BROWN > 0.062
FIGS = {}


def fig(n):
    return lambda f: FIGS.setdefault(n, f)


def panels(k, w=10.4, h=3.9, **kw):
    f, ax = plt.subplots(1, k, figsize=(w, h), constrained_layout=True, **kw)
    return f, np.atleast_1d(ax)


def show(ax, im, title="", **kw):
    ax.imshow(im, **kw); ax.set_title(title); ax.axis("off")


def canvas(w=10.4, h=3.9, x=100, y=38):
    f, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    ax.set_xlim(0, x); ax.set_ylim(0, y); ax.axis("off")
    return f, ax


def box(ax, x, y, w, h, text, c=BLUE, tc="white", fs=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold")


def arrow(ax, a, b, c=GREY, lw=2.5, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=18, color=c, lw=lw, shrinkA=0, shrinkB=0, **kw))


def breast():
    d = load_breast_cancer(); y = (d.target == 0).astype(int)
    return d, y, train_test_split(d.data, y, test_size=0.3, stratify=y, random_state=0)


def nuclei():
    b = filters.gaussian(HED[..., 0], 1.5)
    m = ndi.binary_fill_holes(morphology.remove_small_objects(b > filters.threshold_otsu(b), max_size=40))
    lab = measure.label(m); dist = ndi.distance_transform_edt(m)
    p = peak_local_max(filters.gaussian(dist, 1), min_distance=6, labels=lab)
    s = lab * 0; s[tuple(p.T)] = range(1, len(p) + 1)
    return lab, segmentation.watershed(-dist, s, mask=m)


@fig(1)
def _():
    f, ax = panels(2); show(ax[0], IHC, "The photo: 512 x 512 pixels")
    r, c, k = 96, 196, 8
    ax[0].add_patch(Rectangle((c - 6, r - 6), k + 12, k + 12, fill=False, ec=RED, lw=3))
    z = IHC[r:r + k, c:c + k]; show(ax[1], z, "Zoomed in: the red value of each pixel")
    for i in range(k):
        for j in range(k):
            ax[1].text(j, i, z[i, j, 0], ha="center", va="center", fontsize=11, color="white" if z[i, j].mean() < 140 else INK)
    return f


@fig(2)
def _():
    f, ax = plt.subplots(1, 4, figsize=(10.4, 3.6), constrained_layout=True, gridspec_kw={"width_ratios": [4, 2.6, 1.7, 1.1]})
    for a, l in zip(ax, range(4)):
        show(a, IHC[::2 ** l, ::2 ** l], ["Level 0\nfull size", "Level 1", "Level 2", "Level 3\noverview"][l])
    ax[0].add_patch(Rectangle((180, 150), 130, 130, fill=False, ec=RED, lw=3)); ax[0].text(245, 140, "read only this", color=RED, ha="center", fontweight="bold", backgroundcolor="white")
    return f


@fig(3)
def _():
    f, ax = panels(2, gridspec_kw={"width_ratios": [1, 1.25]}); show(ax[0], IHC[60:360, 60:360], "IHC: brown = protein found")
    a = ax[1]; a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 6); a.set_title("Usual pattern of the tumour cells")
    for j, t in enumerate(["CHL", "NLPHL"]): a.text(5.2 + j * 3, 5.3, t, ha="center", fontweight="bold")
    for i, (m, p, q) in enumerate([("CD30", 1, 0), ("CD15", 1, 0), ("CD20", 0, 1), ("GATA3", 2, 0)]):
        y = 4.2 - i * 1.15; a.text(0.8, y, m, va="center", fontweight="bold")
        for j, v in enumerate((p, q)):
            a.add_patch(Circle((5.2 + j * 3, y), .42, fc=["#cfdcec", "#8a5a2b", "#c39a6b"][v], ec=INK)); a.text(5.85 + j * 3, y, ["negative", "positive", "often +"][v], va="center", fontsize=12)
    return f


@fig(4)
def _():
    f, ax = panels(3); show(ax[0], IHC, "Original")
    show(ax[1], HED[..., 0], "Blue dye (hematoxylin)", cmap="Blues", vmax=np.percentile(HED[..., 0], 99.5)); show(ax[2], BROWN, "Brown dye (DAB)", cmap="YlOrBr", vmax=np.percentile(BROWN, 99.5))
    return f


@fig(5)
def _():
    a = IHC / 255.0; b = np.clip(a * [.95, .80, .85] - .05, 0, 1)
    m = (b - b.mean((0, 1))) / b.std((0, 1)) * a.std((0, 1)) + a.mean((0, 1))
    f, ax = panels(3); show(ax[0], a, "Lab A (reference)"); show(ax[1], b, "Lab B"); show(ax[2], np.clip(m, 0, 1), "Lab B, normalized"); return f


@fig(6)
def _():
    g = rgb2gray(IHC); f, ax = panels(3)
    for a, s in zip(ax, (0, 1, 3)):
        p = filters.gaussian(g, s) if s else g; im = filters.gaussian(IHC, s, channel_axis=-1) if s else IHC
        show(a, im[150:350, 150:350], f"sharpness {filters.laplace(p).var() * 1e4:.1f}")
    return f


@fig(7)
def _():
    f, ax = plt.subplots(figsize=(6.2, 6.2), constrained_layout=True); show(ax, IHC)
    for r in range(0, 512, 128):
        for c in range(0, 512, 128):
            s = MASK[r:r + 128, c:c + 128].mean(); k = s > .5
            ax.add_patch(Rectangle((c + 4, r + 4), 119, 119, fill=False, ec="#19a35b" if k else "white", lw=5 if k else 1.5))
            ax.text(c + 64, r + 64, f"{s:.0%}", ha="center", va="center", fontweight="bold", fontsize=15, color=INK, bbox=dict(fc="white", ec="none", alpha=.85, pad=3))
    return f


@fig(8)
def _():
    g = rgb2gray(IHC)[100:300, 100:300]; f, ax = panels(3); show(ax[0], g, "Tissue in grey", cmap="gray")
    show(ax[1], ndi.uniform_filter(g, 9), "Blurring filter", cmap="gray"); show(ax[2], filters.sobel(filters.gaussian(g, 1)), "Edge filter", cmap="magma"); return f


@fig(9)
def _():
    f, ax = panels(2); ax[0].hist(BROWN.ravel(), 120, range=(0, .4), color="#c39a6b"); ax[0].axvline(.062, color=RED, lw=3)
    ax[0].text(.07, ax[0].get_ylim()[1] * .8, "cut-off 0.062", color=RED, fontweight="bold"); ax[0].set(xlabel="how brown", ylabel="number of pixels", title="All pixels"); ax[0].set_yticks([])
    show(ax[1], MASK, "White = above the cut-off", cmap="gray"); return f


@fig(10)
def _():
    m = MASK[250:450, 100:300]; c = morphology.remove_small_objects(ndi.binary_closing(ndi.binary_opening(m, np.ones((3, 3))), np.ones((5, 5))), max_size=60)
    f, ax = panels(2, 8.4, 4.2); show(ax[0], m, f"Before: {measure.label(m).max()} objects", cmap="gray"); show(ax[1], c, f"After: {measure.label(c).max()} objects", cmap="gray"); return f


@fig(11)
def _():
    a, b = nuclei(); f, ax = panels(2, 9.4, 4.7); s = np.s_[180:380, 180:380]
    for x, l, t in ((ax[0], a, "Before: touching cells stuck"), (ax[1], b, "After watershed: split")):
        show(x, segmentation.mark_boundaries(np.kron(IHC[s], np.ones((3, 3, 1), int)).astype(np.uint8), np.kron(l[s], np.ones((3, 3), int)), color=(1, .1, .1), mode="thick"), t)
    return f


@fig(12)
def _():
    s = np.s_[180:330, 180:330]; f, ax = panels(3); l = measure.label(nuclei()[1][s]); big = [p for p in measure.regionprops(l) if p.area > 150]
    show(ax[0], IHC[s], "Classify"); ax[0].text(75, 138, "contains stained tissue", ha="center", color="white", fontweight="bold", bbox=dict(fc=GREEN, ec="none"))
    show(ax[1], IHC[s], "Detect")
    for p in big: r0, c0, r1, c1 = p.bbox; ax[1].add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec=RED, lw=2))
    k = np.isin(l, [p.label for p in big]) * l; show(ax[2], segmentation.mark_boundaries(np.kron(IHC[s], np.ones((4, 4, 1), int)).astype(np.uint8), np.kron(k, np.ones((4, 4), int)), color=(1, .1, .1), mode="thick"), "Segment"); return f


@fig(13)
def _():
    l = nuclei()[1]; t = measure.regionprops_table(l, BROWN, properties=("area", "mean_intensity")); f, ax = plt.subplots(figsize=(8.4, 4.3), constrained_layout=True)
    p = t["mean_intensity"] > .062; ax.scatter(t["area"][~p], t["mean_intensity"][~p], c=BLUE, s=28, label="mostly blue"); ax.scatter(t["area"][p], t["mean_intensity"][p], c="#8a5a2b", s=28, label="mostly brown")
    ax.axhline(.062, color=RED, ls="--"); ax.set(xscale="log", xlabel="area in pixels (log scale)", ylabel="how brown", title="Each dot is one nucleus"); ax.legend(frameon=False); return f


@fig(14)
def _():
    cs = ["#a9c3dd", "#e6cfa8", "#c39a5b", "#7a4a1e"]; v = [40, 20, 25, 15]; f, ax = panels(2)
    ax[0].axis("off"); ax[0].set_aspect("equal"); order = np.repeat(range(4), v)
    for i, k in enumerate(order): ax[0].add_patch(Circle((i % 20, -(i // 20)), .42, fc=cs[k], ec=INK, lw=.6))
    ax[0].set_xlim(-1, 20); ax[0].set_ylim(-5, 1); ax[0].set_title("100 practice cells")
    left = 0
    for n, s, k in ((20, 1, 1), (25, 2, 2), (15, 3, 3)):
        ax[1].barh(0, n * s, left=left, color=cs[k], ec="white", height=.5); ax[1].text(left + n * s / 2, 0, f"{n} x {s}\n= {n * s}", ha="center", va="center", color="white" if k > 1 else INK, fontweight="bold"); left += n * s
    ax[1].set_xlim(0, 120); ax[1].set_ylim(-.8, .8); ax[1].axis("off"); ax[1].set_title("H-score = 115 (highest possible 300)"); return f


@fig(15)
def _():
    im = IHC[205:305, 262:362]; f, ax = plt.subplots(figsize=(4.8, 4.8), constrained_layout=True); show(ax, im, "Dice = 2 x shared / (first + second)", alpha=.55); ax.title.set_fontsize(12)
    ax.add_patch(Circle((47, 50), 26, fc="#2f7d5b55", ec=BLUE, lw=4)); ax.add_patch(Circle((55, 50), 26, fc="none", ec=ORANGE, lw=4))
    ax.text(3, 10, "reader 1", color=BLUE, fontweight="bold", backgroundcolor="white"); ax.text(70, 10, "reader 2", color=ORANGE, fontweight="bold", backgroundcolor="white"); return f


def table2(ax, v, rows, cols, good, fs=20):
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    for i in range(2):
        for j in range(2):
            ax.add_patch(Rectangle((j, 1 - i), 1, 1, fc="#cfe8da" if (i, j) in good else "#f7d9d2", ec="white", lw=4)); ax.text(j + .5, 1.5 - i, v[i][j], ha="center", va="center", fontsize=fs, fontweight="bold")
    ax.set_xticks([.5, 1.5], cols); ax.set_yticks([1.5, .5], rows); ax.xaxis.tick_top(); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)


@fig(16)
def _():
    f, ax = plt.subplots(figsize=(6.6, 4), constrained_layout=True); table2(ax, [[20, 5], [10, 15]], ["Reader 1: +", "Reader 1: -"], ["Reader 2: +", "Reader 2: -"], [(0, 0), (1, 1)]); return f


@fig(17)
def _():
    f, ax = canvas(); cs = [BLUE, ORANGE, GREEN, "#7a55a5", "#c78a12", RED]; rng = np.random.default_rng(3)
    for x0, t, sc, c in ((2, "Wrong: patches mixed", "100%  (false)", RED), (53, "Right: split by patient", "45%  (true: guessing)", GREEN)):
        ax.text(x0 + 22, 35, t, ha="center", fontweight="bold", color=c, fontsize=15)
        for q, (n, wx) in enumerate((("training", 0), ("test", 30))): ax.add_patch(Rectangle((x0 + wx, 8), 28 if not q else 15, 22, fc=PALE, ec=GREY)); ax.text(x0 + wx + (14 if not q else 7.5), 9.3, n, ha="center", fontsize=12)
        p = np.repeat(range(6), 4); p = rng.permutation(p) if x0 < 9 else p
        for i in range(24):
            te = i >= 16; k = i - 16 if te else i; w = 2 if te else 4
            ax.add_patch(Rectangle((x0 + (33 if te else 4) + (k % w) * 5.5, 25 - (k // w) * 4), 3.6, 3, fc=cs[p[i]]))
        ax.text(x0 + 22, 3, sc, ha="center", fontsize=16, fontweight="bold", color=c)
    return f


@fig(18)
def _():
    f, ax = panels(2); ax[0].axis("off"); ax[0].set_aspect("equal"); ax[0].set_title("100 cases: 95 CHL, 5 NLPHL")
    for i in range(100): ax[0].add_patch(Circle((i % 20, -(i // 20)), .4, fc=ORANGE if i >= 95 else "#a9c3dd"))
    ax[0].set_xlim(-1, 20); ax[0].set_ylim(-5, 1); b = ax[1].bar(["accuracy", "NLPHL\nfound", "balanced\naccuracy"], [.95, 0, .5], color=[GREY, RED, BLUE]); ax[1].bar_label(b, ["95%", "0%", "50%"], fontweight="bold"); ax[1].set(ylim=(0, 1.1), title="A lazy model: always CHL"); ax[1].set_yticks([]); return f


@fig(19)
def _():
    p = IHC[:128, :128]; q = p[:, ::-1]; f, ax = panels(6, 10.4, 2.2); w = np.clip(p * [1.08, .95, .9], 0, 255).astype(np.uint8)
    for a, (im, t) in zip(ax, [(p, "original"), (np.rot90(p), "turned"), (np.rot90(p, 2), "turned twice"), (q, "flipped"), (np.rot90(q), "flip + turn"), (w, "colour")]): show(a, im, t); a.title.set_fontsize(12)
    return f


@fig(20)
def _():
    f, ax = canvas(); 
    for x, t, c, L in ((3, "Before (invented person)", RED, ["Name: Example Person", "Hospital no: A-1234", "Biopsy: 2024-03-05", "Age: 34    Sex: F", "GATA3: 60%"]), (56, "After", GREEN, ["Case: case_001", "Age group: 30-39", "Sex: F", "GATA3: 60%"])):
        ax.add_patch(FancyBboxPatch((x, 3), 40, 27, boxstyle="round,pad=0,rounding_size=1.5", fc="white", ec=c, lw=3)); ax.text(x + 20, 33, t, ha="center", color=c, fontweight="bold", fontsize=15)
        for i, l in enumerate(L):
            y = 26 - i * 5; ax.text(x + 3, y, l, va="center", fontsize=14)
            if x < 9 and i < 3: ax.plot([x + 2, x + 37], [y, y], color=RED, lw=2.5)
    arrow(ax, (45, 17), (54, 17), INK); return f


@fig(21)
def _():
    d, y, _ = breast(); x = d.data[:, 0]; m = LogisticRegression().fit(x[:, None], y); g = np.linspace(6, 28, 300); f, ax = plt.subplots(figsize=(8.4, 4.2), constrained_layout=True)
    j = np.random.default_rng(0).uniform(-.03, .03, len(x)); ax.scatter(x, y + j, c=np.where(y, ORANGE, BLUE), s=12, alpha=.5); ax.plot(g, m.predict_proba(g[:, None])[:, 1], color=INK, lw=3.5)
    ax.set(xlabel="average nucleus radius", ylabel="chance of cancer", title="569 real biopsies"); ax.set_yticks([0, .5, 1], ["0%", "50%", "100%"]); ax.text(22, .88, "cancer", color=ORANGE, fontweight="bold"); ax.text(6.4, .09, "not cancer", color=BLUE, fontweight="bold"); return f


@fig(22)
def _():
    d, y, (a, b, ya, yb) = breast(); t = DecisionTreeClassifier(max_depth=2, random_state=0).fit(a, ya); f, ax = plt.subplots(figsize=(10.4, 4.8), constrained_layout=True)
    plot_tree(t, feature_names=list(d.feature_names), class_names=["not cancer", "cancer"], filled=True, rounded=True, impurity=False, fontsize=12, ax=ax); return f


@fig(23)
def _():
    f, ax = canvas(h=4); L = [(24, [28, 19, 10]), (51, [32, 23, 14, 5]), (78, [19])]
    for (x, a), (u, b) in zip(L, L[1:]):
        for p in a:
            for q in b: ax.plot([x, u], [p, q], color="#b9c4d0", lw=1.8, zorder=1)
    for (x, a), c in zip(L, (BLUE, ORANGE, GREEN)):
        for p in a: ax.scatter([x], [p], s=900, color=c, zorder=2)
    for p, t in zip(L[0][1], ("size", "brownness", "roundness")): ax.text(20, p, t, ha="right", va="center", fontweight="bold")
    ax.text(51, 36.5, "hidden layer", ha="center", fontweight="bold"); ax.text(83, 19, "CHL or\nNLPHL?", va="center", fontweight="bold"); return f


@fig(24)
def _():
    g = rgb2gray(IHC)[100:356, 100:356]; pool = lambda z, k: z[:len(z) // k * k, :len(z) // k * k].reshape(len(z) // k, k, -1, k).max((1, 3)); e = np.maximum(0, ndi.sobel(filters.gaussian(g, 1), 1)); p = pool(e, 4); q = pool(np.maximum(0, ndi.gaussian_filter(p, 1.5) - p.mean()), 4)
    f, ax = panels(4, 10.4, 3.1); show(ax[0], IHC[100:356, 100:356], "patch"); show(ax[1], e, "filter + ReLU", cmap="magma"); show(ax[2], p, "pooled (smaller)", cmap="magma"); show(ax[3], q, "filtered, pooled again", cmap="magma"); return f


@fig(25)
def _():
    f, ax = canvas(h=3.2, y=30); box(ax, 1, 9, 13, 12, "your\npatches", GREEN)
    for i, t in enumerate(["edges", "textures", "shapes", "patterns"]): box(ax, 20 + i * 14, 9, 12, 12, t, GREY); arrow(ax, (14.5 if not i else 18 + i * 14, 15), (19.5 + i * 14, 15))
    box(ax, 78, 9, 20, 12, "new last layer:\nCHL / NLPHL", ORANGE); arrow(ax, (74.5, 15), (77.5, 15)); ax.text(47, 25, "already learned from over a million photos: frozen", ha="center", fontweight="bold", color="#5b6b7a"); ax.text(88, 25, "trained by you", ha="center", fontweight="bold", color=ORANGE); return f


@fig(26)
def _():
    f, ax = canvas(h=4.2, y=42); P = [(2, 33, 256), (12, 25, 128), (22, 17, 64), (32, 9, 32)]; w = {256: 9, 128: 9, 64: 9, 32: 9}
    for x, y, s in P:
        box(ax, x, y, w[s], 6, s, BLUE); box(ax, 100 - x - w[s], y, w[s], 6, s, ORANGE); arrow(ax, (x + w[s] + 1, y + 3), (99 - x - w[s], y + 3), GREEN, 2)
    box(ax, 45, 1, 10, 6, 16, INK); ax.text(50, 37.5, "bridges carry fine detail", ha="center", color=GREEN, fontweight="bold")
    for a, b in (((6, 32.5), (11.5, 28.5)), ((16, 24.5), (21.5, 20.5)), ((26, 16.5), (31.5, 12.5)), ((36.5, 8.5), (44.5, 4))): arrow(ax, a, b); arrow(ax, (100 - b[0], b[1]), (100 - a[0], a[1]))
    ax.text(6.5, 40.2, "patch in", ha="center", fontweight="bold", color=BLUE); ax.text(93.5, 40.2, "mask out", ha="center", fontweight="bold", color=ORANGE); return f


@fig(27)
def _():
    s = MASK.reshape(4, 128, 4, 128).mean((1, 3)); w = np.exp(5 * s) / np.exp(5 * s).sum(); f, ax = panels(2, 8.6, 4.3); show(ax[0], IHC, "All patches of the slide")
    show(ax[1], (IHC * (.25 + .75 * np.kron(w / w.max(), np.ones((128, 128))))[..., None]).astype(np.uint8), "Share of attention")
    for r in range(4):
        for c in range(4): ax[1].text(c * 128 + 64, r * 128 + 64, f"{w[r, c]:.0%}", ha="center", va="center", color="white", fontweight="bold")
    return f


@fig(28)
def _():
    f, ax = plt.subplots(figsize=(4.8, 4.8), constrained_layout=True); show(ax, IHC[100:324, 100:324], "224 x 224 patch = 196 squares")
    for k in range(0, 225, 16): ax.axhline(k - .5, color="white", lw=.9); ax.axvline(k - .5, color="white", lw=.9)
    for x, y in ((40, 24), (200, 40), (184, 184), (56, 200), (120, 40)): arrow(ax, (104, 104), (x, y), "#ffd23f", 2.5)
    ax.add_patch(Rectangle((95.5, 95.5), 16, 16, fill=False, ec=RED, lw=4)); return f


@fig(29)
def _():
    f, ax = plt.subplots(figsize=(8.4, 4.2), constrained_layout=True)
    for r, c, t in ((.01, BLUE, "0.01: too slow"), (.1, GREEN, "0.1: good"), (1.1, RED, "1.1: runs away")):
        w, L = 0., []
        for _ in range(21): L.append((w - 3) ** 2); w -= r * 2 * (w - 3)
        ax.plot(L, color=c, lw=3.5, label=t)
    ax.set(ylim=(0, 30), xlabel="training step", ylabel="loss (how wrong)", xticks=range(0, 21, 5)); ax.legend(frameon=False, title="learning rate"); return f


@fig(30)
def _():
    d, y, (a, b, ya, yb) = breast(); D = range(1, 9); T = [DecisionTreeClassifier(max_depth=k, random_state=0).fit(a, ya) for k in D]; s, n = [t.score(a, ya) for t in T], [t.score(b, yb) for t in T]
    f, ax = plt.subplots(figsize=(8.4, 4.2), constrained_layout=True); ax.fill_between(D, n, s, color="#f7d9d2"); ax.plot(D, s, "o-", color=BLUE, lw=3, label="cases it has seen"); ax.plot(D, n, "o-", color=ORANGE, lw=3, label="new cases")
    ax.set(xlabel="levels in the tree", ylabel="correct", ylim=(.82, 1.02), yticks=[.85, .9, .95, 1]); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0)); ax.legend(frameon=False, loc="lower right"); return f


@fig(31)
def _():
    f, ax = canvas(h=3.6, y=36)
    for r in range(5):
        ax.text(1, 27.5 - r * 6, f"round {r + 1}", va="center", fontweight="bold")
        for k in range(5): box(ax, 14 + k * 17, 25 - r * 6, 16, 5, "test" if k == r else "train", ORANGE if k == r else "#a9c3dd", "white" if k == r else INK, 12)
    ax.text(56, 33.5, "all cases, cut into five parts", ha="center", fontweight="bold"); return f


@fig(32)
def _():
    f, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True); table2(ax, [["49\nfound", "11\nmissed"], ["0\nfalse alarm", "10\ncleared"]], ["CHL (60)", "NLPHL (10)"], ["GATA3 positive", "GATA3 negative"], [(0, 0), (1, 1)], 18); ax.set_xlabel("Published counts: Rashad et al. 2022", fontsize=12); return f


@fig(33)
def _():
    d, y, (a, b, ya, yb) = breast(); p = make_pipeline(StandardScaler(), LogisticRegression()).fit(a, ya).predict_proba(b)[:, 1]; x, t, _ = roc_curve(yb, p); f, ax = plt.subplots(figsize=(5.6, 5), constrained_layout=True)
    ax.plot(x, t, color=BLUE, lw=3.5); ax.plot([0, 1], [0, 1], "--", color=GREY); ax.text(.52, .44, "guessing", color="#5b6b7a", rotation=40)
    for c, k, dy in ((.5, GREEN, -.24), (.2, ORANGE, -.12)): q = p > c; u, v = q[yb == 0].mean(), q[yb == 1].mean(); ax.scatter([u], [v], s=130, color=k, zorder=3); ax.annotate(f"cut-off {c:.0%}", (u, v), (u + .06, v + dy), color=k, fontweight="bold", arrowprops=dict(arrowstyle="-", color=k))
    ax.set(xlabel="false alarms", ylabel="cancers found", title=f"AUC = {roc_auc_score(yb, p):.3f}"); return f


@fig(34)
def _():
    f, ax = panels(2)
    for i, (n, k, t) in enumerate((("sensitivity\n49 of 60", 49, 60), ("specificity\n10 of 10", 10, 10))):
        c = binomtest(k, t).proportion_ci(method="wilson"); ax[0].plot([c.low, c.high], [i, i], color=BLUE, lw=6); ax[0].scatter([k / t], [i], s=150, color=ORANGE, zorder=3); ax[0].text((c.low + c.high) / 2, i + .16, f"{c.low:.0%} to {c.high:.0%}", ha="center")
    ax[0].set_yticks([0, 1], ["sensitivity\n49 of 60", "specificity\n10 of 10"]); ax[0].set(xlim=(.5, 1.03), ylim=(-.5, 1.6), title="Published counts"); ax[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    N = np.arange(5, 201); ax[1].plot(N, [binomtest(int(n), int(n)).proportion_ci(method="wilson").low for n in N], color=BLUE, lw=3.5); ax[1].set(xlabel="number of cases, all correct", title="Lowest value still possible", ylim=(.5, 1.02)); ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0)); return f


@fig(35)
def _():
    f, ax = plt.subplots(figsize=(7, 4), constrained_layout=True); b = ax.bar(["CHL\n(49 of 60)", "NLPHL\n(0 of 10)"], [49 / 60, 0], color=["#8a5a2b", GREY], width=.5); ax.bar_label(b, ["82%", "0%"], fontweight="bold", fontsize=16); ax.set(ylim=(0, 1.05), title="GATA3 positive (Rashad et al. 2022)"); ax.set_yticks([]); return f


@fig(36)
def _():
    d, y, (a, b, ya, yb) = breast(); p = make_pipeline(StandardScaler(), LogisticRegression()).fit(a, ya).predict_proba(b)[:, 1]; f, ax = plt.subplots(figsize=(5.8, 5), constrained_layout=True); ax.plot([0, 1], [0, 1], ":", color=GREY, lw=3)
    e = np.linspace(0, 1, 5); g = np.digitize(p, e[1:-1]); X = [p[g == k].mean() for k in range(4)]; Y = [yb[g == k].mean() for k in range(4)]; ax.plot(X, Y, "o-", color=BLUE, lw=3, ms=9)
    for k in range(4): ax.annotate(f"{(g == k).sum()} cases", (X[k], Y[k]), (10, -18) if k < 3 else (-72, 4), textcoords="offset points", fontsize=11)
    ax.set(xlabel="chance the model stated", ylabel="how often it was cancer", xlim=(-.03, 1.05), ylim=(-.08, 1.1)); return f


@fig(37)
def _():
    m = np.array([[MASK[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32].sum() for c in range(16)] for r in range(16)]); f, ax = panels(2, 8.6, 4.3); show(ax[0], IHC, "The photo"); show(ax[1], rgb2gray(IHC), "What mattered (red)", cmap="gray"); ax[1].imshow(ndi.zoom(m / m.max(), 32, order=1), cmap="jet", alpha=.5); return f


@fig(38)
def _():
    f, ax = panels(2)
    for a, v, l, t, c in ((ax[0], [.953, .860], ["95.3%", "86.0%"], "Correct", BLUE), (ax[1], [4, 24], ["4", "24"], "False alarms", RED)): b = a.bar(["same lab", "other lab\n(+10%)"], v, color=[c, ORANGE], width=.55); a.bar_label(b, l, fontweight="bold", fontsize=15); a.set_title(t); a.set_yticks([]); a.set_ylim(0, max(v) * 1.18)
    return f


@fig(39)
def _():
    f, ax = canvas(h=3.4, y=32); S = [("Slides", "case list\nscanner"), ("Patches", "size, zoom\nkept / dropped"), ("Split", "which case\nin which part"), ("Training", "code version\nseed, settings"), ("Results", "scores with\nintervals")]
    for i, (a, b) in enumerate(S):
        x = 1 + i * 20.3; box(ax, x, 18, 16.5, 9, a, BLUE); ax.text(x + 8.2, 9, b, ha="center", va="center"); 
        if i < 4: arrow(ax, (x + 17, 22.5), (x + 20, 22.5))
    ax.text(50, 2.2, "save this at every step", ha="center", color=GREEN, fontweight="bold"); return f


@fig(40)
def _():
    f, ax = canvas(h=3.8); box(ax, 1, 15, 14, 10, "slide", GREY); box(ax, 21, 15, 15, 10, "scanner", GREY); box(ax, 42, 15, 14, 10, "model", BLUE); box(ax, 64, 26, 34, 9, "clear: gives a suggestion", GREEN); box(ax, 64, 14.5, 34, 9, "not sure: more stains", ORANGE); box(ax, 64, 1.5, 34, 9, "PATHOLOGIST decides", INK)
    for a, b in (((15.5, 20), (20.5, 20)), ((36.5, 20), (41.5, 20)), ((56.5, 21), (63.5, 30)), ((56.5, 19), (63.5, 19))): arrow(ax, a, b)
    arrow(ax, (81, 14), (81, 11)); ax.plot([98.6, 99.6, 99.6], [30, 30, 6], color=GREY, lw=2.5); arrow(ax, (99.6, 6), (98.3, 6)); return f


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for n in [int(a) for a in sys.argv[1:]] or sorted(FIGS):
        b = io.BytesIO(); f = FIGS[n](); f.savefig(b, dpi=110, facecolor="white"); plt.close(f)
        Image.open(b).convert("RGB").save(OUT / f"{n:02}.webp", quality=86)
    print(len(list(OUT.glob("*.webp"))), "pictures")
