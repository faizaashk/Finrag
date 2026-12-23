"""Fix characters that PDF fonts extract wrongly (mainly the rupee sign)."""
import re

_PATTERNS = [
    (re.compile(r"\(J\)"), "(\u20b9)"),  # TCS font draws the rupee sign as J
    (re.compile(r"\(\s*[IHn]\s*crore\s*\)"), "(₹ crore)"),
    (re.compile(r"\b([Ii]n) [IHn](?=\s+crore)"), r"\1 ₹"),
    (re.compile(r"\b([Ii]n) (?:I|H)$"), r"\1 ₹"),
    (re.compile(r"(?<![A-Za-z0-9])(?:I|H)(?=\d[\d,]*(?:\.\d+)?\s*(?:crore|lakh|million|billion))"), "₹"),
]


_SPACED_NUMBER = re.compile(r"^\(?\d{1,3}( \d{2})*( \d{3})\)?$")  # Indian grouping with a lost comma


def normalize_text(text: str) -> str:
    text = text.replace("\u25a0", "₹")  # black square = missing rupee glyph
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    if _SPACED_NUMBER.match(text.strip()):
        text = text.strip().replace(" ", ",")
    return text
