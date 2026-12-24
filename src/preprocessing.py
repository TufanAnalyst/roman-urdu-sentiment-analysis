import re


def clean_text(t):
    t = t.lower()
    t = re.sub(r"http\S+", " ", t)
    t = re.sub(r"[@#]\s*\w+(?:\s*_\s*\w+)*", " ", t)   # "@ name" and "@ get _ lost"
    t = re.sub(r"(.)\1{2,}", r"\1", t)                  # bakwaaas -> bakwas
    t = re.sub(r"\s+", " ", t).strip()
    return t
