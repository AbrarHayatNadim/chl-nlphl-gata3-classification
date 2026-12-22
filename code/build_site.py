"""Builds the website pages: a hub, the concepts, the software map and the study data page.

python3 code/build_site.py ../abrarhayatnadim.github.io/research/chl-nlphl
"""
import html
import json
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

from software import SOFTWARE

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/AbrarHayatNadim/chl-nlphl-gata3-classification"
LABELS = {"What it is": "what", "Example with data": "ex", "Picture": "pic", "Software": "soft",
          "সহজ কথায়": "bwhat", "উদাহরণ": "bex", "ছবিতে": "bpic", "সফটওয়্যার": "bsoft"}
SHORT = ["Slides", "Cells", "Data", "Models", "Proof"]
BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
esc = lambda s: html.escape(str(s), quote=False)


def inline(s):
    return re.sub(r"`(.+?)`", r"<code>\1</code>", esc(s))


def chapters():
    out = []
    for p in sorted((ROOT / "concepts").glob("[1-9]-*.md")):
        head, *parts = re.split(r"^## (?=\d+\. )", p.read_text(encoding="utf-8"), flags=re.M)
        title, intro_en, intro_bn = [x.strip() for x in head.strip().split("\n\n")]
        en, bn = title[2:].split(" · ")
        c = {"slug": p.stem[2:], "no": int(p.stem[0]), "en": en, "bn": bn, "ien": intro_en, "ibn": intro_bn, "topics": []}
        for part in parts:
            line, _, body = part.partition("\n")
            no, name = line.split(". ", 1)
            ten, tbn = name.split(" · ")
            t = {"no": int(no), "en": ten, "bn": tbn, "code": re.findall(r"^```(\w+)\n(.*?)^```", body, flags=re.M | re.S)}
            for label, text in re.findall(r"^\*\*(.+?):\*\* (.+)$", re.sub(r"^```.*?^```", "", body, flags=re.M | re.S), flags=re.M):
                t[LABELS[label]] = text
            missing = set(LABELS.values()) - set(t)
            assert not missing and t["code"], (no, missing)
            c["topics"].append(t)
        out.append(c)
    return out


LANG_BAR = """<div class="lang" role="group" aria-label="Language">
        <button type="button" data-lang="both" aria-pressed="true">Both · <span lang="bn">দুটোই</span></button>
        <button type="button" data-lang="bn" aria-pressed="false" lang="bn">বাংলা</button>
        <button type="button" data-lang="en" aria-pressed="false">English</button>
      </div>"""


def page(path, title, desc, depth, nav, hero, body):
    up, here = "../" * (depth + 2), "../" * depth
    links = "\n".join(f'        <li><a href="{u}">{t}</a></li>' for u, t in nav)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title} | Abrar Hayat Nadim</title>
  <meta name="description" content="{html.escape(desc)}">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;500;600;700&family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="{up}css/site.css">
  <link rel="stylesheet" href="{here or './'}easy.css">
</head>
<body class="academic">
  <nav class="nav" id="nav">
    <div class="wrap">
      <a class="brand" href="{up}">Abrar Hayat Nadim<span>Research</span></a>
      <button class="nav-toggle" aria-label="Open menu" onclick="document.getElementById('nav').classList.toggle('open')">Menu</button>
      <ul>
{links}
        <li><a href="{up}research/">All projects</a></li>
        <li class="switch-mobile"><a href="{up}professional/">Professional portfolio &rarr;</a></li>
      </ul>
      <a class="switch" href="{up}professional/">Professional &rarr;</a>
    </div>
  </nav>
  <header class="hero">
    <div class="wrap">
{hero}
      {LANG_BAR}
    </div>
  </header>
{body}
  <footer>
    <div class="wrap">
      <span>&copy; 2026 Abrar Hayat Nadim</span>
      <span><a href="{up}research/">Research projects</a> &middot; <a href="{REPO}">Code on GitHub</a></span>
    </div>
  </footer>
  <script src="{here or './'}easy.js"></script>
</body>
</html>
""", encoding="utf-8")


def both(en, bn, tag="p", cls=""):
    c = f" {cls}" if cls else ""
    return f'<{tag} class="for-en{c}">{en}</{tag}><{tag} class="for-bn{c}" lang="bn">{bn}</{tag}>'


def topic_html(t, root):
    lang, code = t["code"][0]
    w, h = Image.open(ROOT / "img" / f"{t['no']:02}.webp").size
    if lang == "python":
        note, out = "", f'<div class="out-label">It prints · <span lang="bn">ফলাফল</span></div><pre class="out">{esc(t["code"][1][1])}</pre>'
    else:
        note, out = '<p class="note">This one needs PyTorch and was not run for this page, so no result is shown. · <span lang="bn">এটা চালাতে PyTorch লাগে; এই পাতার জন্য চালানো হয়নি, তাই ফলাফল দেখানো হলো না।</span></p>', ""
    return f"""    <article class="topic" id="c{t['no']}">
      <h2><span class="num">{t['no']}</span><span><span class="t-en">{esc(t['en'])}</span><span class="t-bn" lang="bn">{t['bn']}</span></span></h2>
      <figure class="pic"><a href="{root}img/{t['no']:02}.webp" aria-label="Open the picture full size"><img src="{root}img/{t['no']:02}.webp" width="{w}" height="{h}" loading="lazy" alt="{html.escape(t['pic'])}"></a>
        <figcaption><span class="zoom">Tap to enlarge · <span lang="bn">বড় করতে চাপুন</span></span>{both(inline(t['pic']), inline(t['bpic']))}</figcaption></figure>
      <div class="pair">
        <div class="side bn" lang="bn">
          <h3>সহজ কথায়</h3><p>{inline(t['bwhat'])}</p>
          <h3>উদাহরণ</h3><p class="story">{inline(t['bex'])}</p>
          <h3>কোন সফটওয়্যারে</h3><p>{inline(t['bsoft'])}</p>
        </div>
        <div class="side en">
          <h3>What it is</h3><p>{inline(t['what'])}</p>
          <h3>Example with data</h3><p class="story">{inline(t['ex'])}</p>
          <h3>Which software</h3><p>{inline(t['soft'])}</p>
        </div>
      </div>
      <details><summary>See the code · <span lang="bn">কোড দেখুন</span></summary>{note}<pre>{esc(code.rstrip())}</pre>{out}</details>
    </article>
"""


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    m, r = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** .5 / d
    return max(0, m - r), min(1, m + r)


def results_rows(r):
    """Table rows (English, Bangla, value). Unfilled values are shown as not published yet."""
    rows = [("CHL cases", "CHL রোগী", r["chl_cases"]), ("NLPHL cases", "NLPHL রোগী", r["nlphl_cases"]),
            ("GATA3 positive among CHL", "CHL-এ GATA3 পজিটিভ", r["gata3_positive_chl"]),
            ("GATA3 positive among NLPHL", "NLPHL-এ GATA3 পজিটিভ", r["gata3_positive_nlphl"]),
            ("Rule for “positive”", "“পজিটিভ” ধরার নিয়ম", r["positive_cutoff"])]
    n1, n2, a, b = (r[k] for k in ("chl_cases", "nlphl_cases", "gata3_positive_chl", "gata3_positive_nlphl"))
    if None not in (n1, n2, a, b):
        from scipy.stats import fisher_exact
        show = lambda k, n: "{:.0%} (95% CI {:.0%} to {:.0%})".format(k / n, *wilson(k, n))
        sens, spec, p = show(a, n1), show(n2 - b, n2), f"p = {fisher_exact([[a, n1 - a], [b, n2 - b]])[1]:.2g}"
    else:
        sens = spec = p = None
    return rows + [("Sensitivity for CHL", "সেনসিটিভিটি", sens), ("Specificity", "স্পেসিফিসিটি", spec), ("Fisher's exact test", "ফিশারের পরীক্ষা", p),
                   ("Machine learning model", "মেশিন লার্নিং মডেল", r["model"]), ("How it was tested", "কীভাবে পরীক্ষা হয়েছে", r["validation"]), ("Model AUC", "মডেলের AUC", r["model_auc"])]


STUDIES = [
    ("Kezlarian et al., 2019", "https://pubmed.ncbi.nlm.nih.gov/28877074/", "80%", "49 cases", 80, None, "17 cases, share not listed here"),
    ("Rashad et al., 2022", "https://journals.ekb.eg/article_255879_a58396d9e4c40b912624c58b73b473ba.pdf", "82%", "49 of 60", 82, 0, "0 of 10"),
    ("Rahnavard et al., 2025", "https://journal.waocp.org/article_91627.html", "63%", "of 30 cases", 63, 0, "0 of 30"),
]


def main(out):
    chs = chapters()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(ROOT / "img", out / "img")
    for f in ("easy.css", "easy.js"):
        shutil.copy(ROOT / "code" / f, out / f)
    names = {t["no"]: (c["slug"], t["en"]) for c in chs for t in c["topics"]}
    count = len(names)
    crumb = lambda up, *rest: '      <div class="crumbs"><a href="' + "../" * (up + 1) + '">Research projects</a> / ' + " / ".join(rest) + "</div>\n"

    # hub
    page(out / "index.html", "CHL vs. NLPHL: an AI virtual marker", "A Hodgkin lymphoma project in two parts: the concepts behind it in English and Bangla, and the study data.", 0,
         [("concepts/", "Concepts"), ("concepts/software/", "Software"), ("data/", "Study data")],
         crumb(0, "CHL vs. NLPHL") + """      <h1>CHL vs. NLPHL: an AI virtual marker</h1>
      <div class="role" lang="bn">হজকিন লিম্ফোমার দুই ধরন আলাদা করতে এআই ভার্চুয়াল মার্কার</div>
      """ + both("Two kinds of Hodgkin lymphoma can look alike under the microscope. This project measures one protein, GATA3, and asks whether a computer can learn to tell them apart from the slide image.",
                 "দুই ধরনের হজকিন লিম্ফোমা মাইক্রোস্কোপে অনেক সময় একই রকম দেখায়। এই প্রকল্পে GATA3 নামের একটা প্রোটিন মাপা হয়, আর দেখা হয় কম্পিউটার স্লাইডের ছবি দেখে দুটোকে আলাদা করতে শিখতে পারে কি না।"),
         f"""  <main class="wrap easy">
    <div class="two">
      <section class="card part">
        <h2><span class="part-no">Part 1</span> Concepts <span class="t-bn" lang="bn">ধারণা</span></h2>
        {both(f"{count} ideas a medical image and machine learning engineer must know. Each has a picture, an example with data, code and the software that does it.", f"মেডিকেল ইমেজ ও মেশিন লার্নিং ইঞ্জিনিয়ারের জানা দরকার এমন {str(count).translate(BN)}টি ধারণা। প্রতিটায় ছবি, তথ্যসহ উদাহরণ, কোড আর কোন সফটওয়্যারে করা যায়।")}
        <div class="btns"><a class="btn" href="concepts/">Open the concepts</a><a class="btn ghost" href="concepts/software/">Which software does what</a></div>
      </section>
      <section class="card part">
        <h2><span class="part-no">Part 2</span> My study data <span class="t-bn" lang="bn">আমার গবেষণার তথ্য</span></h2>
        {both("The study itself: 53 cases at Bangladesh Medical University, what was done, what can be shown, and what other published studies found.", "আসল গবেষণা: বাংলাদেশ মেডিকেল বিশ্ববিদ্যালয়ের ৫৩ জন রোগী, কী করা হয়েছে, কী দেখানো যায়, আর অন্য প্রকাশিত গবেষণায় কী পাওয়া গেছে।")}
        <div class="btns"><a class="btn" href="data/">Open the study data</a></div>
      </section>
    </div>
    <p class="note">For learning and research only, not for diagnosis. · <span lang="bn">শুধু শেখা ও গবেষণার জন্য, রোগ নির্ণয়ের জন্য নয়।</span></p>
  </main>""")

    # concept index
    secs = "".join(f"""    <section class="chapter">
      <h2><a href="{c['slug']}/">{c['no']}. {esc(c['en'])}</a> <span class="t-bn" lang="bn">{c['bn']}</span></h2>
      <ol start="{c['topics'][0]['no']}">{"".join(f'<li data-q="{html.escape((t["en"] + " " + t["bn"]).lower())}"><a href="{c["slug"]}/#c{t["no"]}"><span class="t-en">{esc(t["en"])}</span><span class="t-bn" lang="bn">{t["bn"]}</span></a></li>' for t in c['topics'])}</ol>
    </section>
""" for c in chs)
    page(out / "concepts/index.html", "Medical image AI: the concepts", f"{count} concepts for medical image classification and machine learning, in simple English and Bangla, with pictures and code.", 1,
         [("../", "Project"), ("software/", "Software"), ("../data/", "Study data")],
         crumb(1, '<a href="../">CHL vs. NLPHL</a>', "Concepts") + "      <h1>Medical image AI: the concepts</h1>\n      " +
         both(f"{count} ideas in the order you meet them, from a glass slide to a tool in the hospital.", f"কাচের স্লাইড থেকে হাসপাতালের কাজের যন্ত্র পর্যন্ত, পরপর {str(count).translate(BN)}টি ধারণা।"),
         f"""  <main class="wrap easy">
    <div class="qa-tools"><input type="search" id="q" placeholder="Search a concept / ধারণা খুঁজুন" aria-label="Search the concepts"></div>
    <p class="note" id="none" hidden>No concept matches. · <span lang="bn">মিল পাওয়া যায়নি।</span></p>
{secs}    <div class="btns pager"><a class="btn" href="{chs[0]['slug']}/">Start with concept 1</a><a class="btn ghost" href="software/">Which software does what</a></div>
    <p class="note">The tissue in the pictures is a public teaching sample (colon, FHL2 protein; Center for Microscopy and Molecular Imaging, from scikit-image). The table examples use the public Breast Cancer Wisconsin data. None of it comes from the study patients. · <span lang="bn">ছবির টিস্যু শেখার জন্য সবার খোলা একটা নমুনা (কোলন, FHL2 প্রোটিন)। টেবিলের উদাহরণ খোলা স্তন ক্যান্সার ডেটা থেকে। এই গবেষণার কোনো রোগীর তথ্য নয়।</span></p>
  </main>""")

    # chapters
    for i, c in enumerate(chs):
        toc = "".join(f'<li><a href="#c{t["no"]}"><span class="t-en">{esc(t["en"])}</span><span class="t-bn" lang="bn">{t["bn"]}</span></a></li>' for t in c["topics"])
        prev = f'<a class="btn ghost" href="../{chs[i-1]["slug"]}/">&larr; {esc(chs[i-1]["en"])}</a>' if i else '<a class="btn ghost" href="../">&larr; All concepts</a>'
        nxt = f'<a class="btn" href="../{chs[i+1]["slug"]}/">Next: {esc(chs[i+1]["en"])} &rarr;</a>' if i + 1 < len(chs) else '<a class="btn" href="../software/">Next: which software does what &rarr;</a>'
        page(out / "concepts" / c["slug"] / "index.html", f"{esc(c['en'])}: medical image AI", f"{c['en']}: medical image AI concepts in simple English and Bangla, with pictures and code.", 2,
             [(f"../{o['slug']}/", s) for o, s in zip(chs, SHORT)] + [("../software/", "Software")],
             crumb(2, '<a href="../../">CHL vs. NLPHL</a>', '<a href="../">Concepts</a>', f"Part {c['no']}") + f"      <h1>{esc(c['en'])}</h1>\n      <div class=\"role\" lang=\"bn\">{c['bn']}</div>\n      " + both(esc(c["ien"]), c["ibn"]),
             f"""  <main class="wrap easy">
    <details class="toc" open><summary>{len(c['topics'])} concepts · <span lang="bn">{str(len(c['topics'])).translate(BN)}টি ধারণা</span></summary><ol start="{c['topics'][0]['no']}">{toc}</ol></details>
{''.join(topic_html(t, '../../') for t in c['topics'])}    <div class="btns pager">{prev}{nxt}</div>
  </main>""")

    # software map
    tools = ""
    for en, bn, rows in SOFTWARE:
        tools += f'    <section class="step"><h2>{en} <span class="t-bn" lang="bn">{bn}</span></h2>\n'
        for name, url, use, nums, lic in rows:
            chips = "".join(f'<a href="../{names[n][0]}/#c{n}">{n}. {esc(names[n][1])}</a>' for n in nums)
            tools += f'      <div class="tool"><div><h3><a href="{url}">{esc(name)}</a></h3><span class="lic">{esc(lic)}</span></div><div><p>{esc(use)}</p><div class="chips">{chips}</div></div></div>\n'
        tools += "    </section>\n"
    page(out / "concepts/software/index.html", "Which software does what: medical image AI", "Which free and paid software does which part of a medical image AI project, linked to the concepts.", 2,
         [(f"../{o['slug']}/", s) for o, s in zip(chs, SHORT)] + [("./", "Software")],
         crumb(2, '<a href="../../">CHL vs. NLPHL</a>', '<a href="../">Concepts</a>', "Software") + "      <h1>Which software does what</h1>\n      <div class=\"role\" lang=\"bn\">কোন কাজে কোন সফটওয়্যার</div>\n      " +
         both("Follow the steps from top to bottom. Tap a number to read the concept.", "ওপর থেকে নিচে কাজের ধাপ। কোনো নম্বরে চাপলে সেই ধারণাটা খুলবে।"),
         f"""  <main class="wrap easy">
    <div class="start">{both("<strong>If you install only three:</strong> QuPath for slides and cell counts, Python with scikit-learn for models, and R or SPSS for statistics.", "<strong>শুধু তিনটা নিলে:</strong> স্লাইড ও কোষ গোনার জন্য QuPath, মডেলের জন্য পাইথন ও scikit-learn, আর পরিসংখ্যানের জন্য R বা SPSS।")}</div>
{tools}    <div class="btns pager"><a class="btn ghost" href="../">&larr; All concepts</a><a class="btn" href="../../data/">Study data &rarr;</a></div>
  </main>""")

    # study data
    r = json.loads((ROOT / "data/results.json").read_text(encoding="utf-8"))
    wait = '<span class="wait">Not published yet · <span lang="bn">এখনো প্রকাশিত হয়নি</span></span>'
    rows = "".join(f'<tr><th scope="row">{e} <span class="t-bn" lang="bn">{b}</span></th><td>{wait if v is None else esc(v)}</td></tr>' for e, b, v in results_rows(r))
    if all(v is None for v in r.values()):
        table = '<div class="start">' + both("<strong>Not published yet.</strong> Planned here: cases in each group, GATA3-positive cases in each group, sensitivity and specificity with confidence intervals, Fisher's exact test, and the model's AUC.",
                                              "<strong>এখনো প্রকাশিত হয়নি।</strong> এখানে আসবে: প্রতি দলে কতজন, কতজনের GATA3 পজিটিভ, সেনসিটিভিটি ও স্পেসিফিসিটি (কনফিডেন্স ইন্টারভালসহ), ফিশারের পরীক্ষা আর মডেলের AUC।") + "</div>"
    else:
        table = f'<div class="table-scroll"><table class="plain">{rows}</table></div>'
    bars = ""
    for name, url, pc, n, w, nl, nltext in STUDIES:
        second = f'<div class="bar"><span>NLPHL</span><i><b style="width:{nl}%"></b></i><em>{nl}% <small>{nltext}</small></em></div>' if nl is not None else f'<div class="bar"><span>NLPHL</span><em class="wide"><small>{nltext}</small></em></div>'
        bars += f'<div class="study"><h3><a href="{url}">{name}</a></h3><div class="bar"><span>CHL</span><i><b style="width:{w}%"></b></i><em>{pc} <small>{n}</small></em></div>{second}</div>'
    c = lambda n: f'<a href="../concepts/{names[n][0]}/#c{n}">'
    page(out / "data/index.html", "CHL vs. NLPHL: study data", "The CHL/NLPHL GATA3 study at Bangladesh Medical University: 53 cases, methods, results status and published comparison.", 1,
         [("../", "Project"), ("../concepts/", "Concepts"), ("../concepts/software/", "Software")],
         crumb(1, '<a href="../">CHL vs. NLPHL</a>', "Study data") + "      <h1>My study data</h1>\n      <div class=\"role\" lang=\"bn\">আমার গবেষণার তথ্য</div>\n      " +
         both("53 cases from the Department of Pathology, Bangladesh Medical University, Dhaka. Part of an MD thesis study.", "ঢাকার বাংলাদেশ মেডিকেল বিশ্ববিদ্যালয়ের প্যাথলজি বিভাগের ৫৩ জন রোগী। একটি এমডি থিসিস গবেষণার অংশ।"),
         f"""  <main class="wrap easy">
    <section class="step"><h2>The study <span class="t-bn" lang="bn">গবেষণাটি</span></h2>
      <div class="table-scroll"><table class="plain">
        <tr><th scope="row">Question <span class="t-bn" lang="bn">প্রশ্ন</span></th><td>{both("Can GATA3 staining separate classic Hodgkin lymphoma (CHL) from nodular lymphocyte-predominant Hodgkin lymphoma (NLPHL)?", "GATA3 রং দিয়ে কি CHL আর NLPHL আলাদা করা যায়?")}</td></tr>
        <tr><th scope="row">Cases <span class="t-bn" lang="bn">রোগী</span></th><td>53</td></tr>
        <tr><th scope="row">Measured <span class="t-bn" lang="bn">যা মাপা হয়েছে</span></th><td>{both("GATA3 immunohistochemistry and clinicopathologic features", "GATA3 আইএইচসি আর রোগীর ক্লিনিক্যাল ও প্যাথলজির তথ্য")}</td></tr>
        <tr><th scope="row">My part <span class="t-bn" lang="bn">আমার কাজ</span></th><td>{both("Quantitative and statistical analysis, and a machine learning model for the two subtypes. The clinical reading belongs to the pathologists.", "সংখ্যা ও পরিসংখ্যানের বিশ্লেষণ, আর দুই ধরন আলাদা করার মেশিন লার্নিং মডেল। রোগের ব্যাখ্যা দেন প্যাথলজিস্টরা।")}</td></tr>
        <tr><th scope="row">Next <span class="t-bn" lang="bn">এরপর</span></th><td>{both("An AI virtual marker that reads the slide image itself (in progress)", "এআই ভার্চুয়াল মার্কার, যা স্লাইডের ছবি থেকেই বলবে (কাজ চলছে)")}</td></tr>
      </table></div>
    </section>
    <section class="step"><h2>Results <span class="t-bn" lang="bn">ফলাফল</span></h2>
      {both("Only group totals will be shown here, after the study team approves them. Nothing on this page is estimated or filled in.", "গবেষণা দলের অনুমতি পেলে এখানে শুধু মোট হিসাব দেখানো হবে। এই পাতায় কোনো সংখ্যা আন্দাজে বসানো হয়নি।")}
      {table}
    </section>
    <section class="step"><h2>What other studies found <span class="t-bn" lang="bn">অন্য গবেষণায় যা পাওয়া গেছে</span></h2>
      {both("Share of cases with GATA3-positive tumour cells. These are published numbers from other teams, not from this study.", "কত ভাগ রোগীর টিউমার কোষে GATA3 পজিটিভ। এগুলো অন্য দলের প্রকাশিত সংখ্যা, এই গবেষণার নয়।")}
      <div class="studies">{bars}</div>
      {both(f"A positive GATA3 pointed to CHL in the two studies that list both groups. A negative one does not prove NLPHL, because some CHL cases are negative too. See {c(32)}sensitivity and specificity</a> and {c(34)}confidence intervals</a>.", f"যে দুই গবেষণায় দুই দলেরই হিসাব আছে, সেখানে GATA3 পজিটিভ মানে ছিল CHL। তবে নেগেটিভ মানেই NLPHL নয়, কারণ কিছু CHL-ও নেগেটিভ হয়। দেখুন {c(32)}সেনসিটিভিটি</a> ও {c(34)}কনফিডেন্স ইন্টারভাল</a>।")}
    </section>
    <section class="step"><h2>Privacy <span class="t-bn" lang="bn">গোপনীয়তা</span></h2>
      {both(f"Slide images and case-level records are not shared. Hodgkin lymphoma is rare, so even a few details could point to a person. Read {c(20)}why</a>.", f"স্লাইডের ছবি আর একেক জন রোগীর তথ্য দেওয়া হয় না। রোগটা বিরল, তাই সামান্য তথ্যেও মানুষ চেনা যেতে পারে। {c(20)}কেন, পড়ুন</a>।")}
    </section>
    <div class="btns pager"><a class="btn ghost" href="../">&larr; Project</a><a class="btn" href="../concepts/">Learn the concepts</a></div>
  </main>""")
    print("built", len(list(out.rglob("*.html"))), "pages,", count, "concepts")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
