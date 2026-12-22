"""Runs every Python example in concepts/*.md.

python3 code/run_examples.py           compares each result with the one printed in the text
python3 code/run_examples.py --write   puts the real result into the text
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = re.compile(r"```python\n(.*?)```\n(?:\n```output\n(.*?)```\n)?", re.S)
write, bad, ran = "--write" in sys.argv, 0, 0

for path in sorted((ROOT / "concepts").glob("*.md")):
    def run(match):
        global bad, ran
        code, printed = match.group(1), (match.group(2) or "").rstrip()
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=300)
        real = r.stdout.rstrip()
        ran += 1
        if r.returncode:
            bad += 1
            print(f"ERROR in {path.name}:\n{code}\n{r.stderr[-600:]}")
        elif not write and real != printed:
            bad += 1
            print(f"DIFFERENT in {path.name}\n--- text\n{printed}\n--- real\n{real}")
        return f"```python\n{code}```\n\n```output\n{real}\n```\n"
    text = BLOCK.sub(run, path.read_text(encoding="utf-8"))
    if write:
        path.write_text(text, encoding="utf-8")
print(ran, "examples run,", bad, "problems")
sys.exit(bool(bad))
