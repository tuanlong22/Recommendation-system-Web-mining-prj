"""Kiểm tra bộ gold Hu & Liu (Nokia 6610) và Opinion Lexicon: kích thước, số nhãn, số feature cần ánh xạ."""
import re
import sys
from collections import Counter
from pathlib import Path

RAW = Path(sys.argv[1])
gold = RAW / "huliu" / "customer review data" / "Nokia 6610.txt"
lex = RAW / "lexicon" / "opinion-lexicon-English"

def load_words(p):
    return [l.strip() for l in p.read_text(encoding="latin-1").splitlines() if l.strip() and not l.startswith(";")]

pos, neg = load_words(lex / "positive-words.txt"), load_words(lex / "negative-words.txt")
print(f"Opinion Lexicon: {len(pos)} positive, {len(neg)} negative, total {len(pos)+len(neg)}")

reviews, sentences, labeled_sents = 0, 0, 0
feats, pol = Counter(), Counter()
implicit = 0
for line in gold.read_text(encoding="latin-1").splitlines():
    if line.startswith("[t]"):
        reviews += 1
        continue
    if "##" not in line:
        continue
    sentences += 1
    tags = line.split("##", 1)[0].strip()
    if not tags:
        continue
    labeled_sents += 1
    for m in re.finditer(r"([^,\[\]]+?)\s*\[([+-])\d\]((?:\[[a-z]+\])*)", tags):
        f = m.group(1).strip().lower()
        feats[f] += 1
        pol[m.group(2)] += 1
        if "[u]" in m.group(3) or "[p]" in m.group(3):
            implicit += 1

print(f"Nokia 6610: {reviews} reviews, {sentences} sentences, {labeled_sents} sentences có nhãn")
print(f"  {sum(feats.values())} nhãn feature ({pol['+']} +, {pol['-']} -), {len(feats)} feature khác nhau, {implicit} nhãn ẩn [u]/[p]")
print("  Top 40 feature:", ", ".join(f"{f}({c})" for f, c in feats.most_common(40)))
