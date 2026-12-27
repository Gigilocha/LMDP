import unicodedata
import re

from lmdp.core.data.cleaning.rules.regulars import (
    RE_SPACELIKE,
    RE_SPACES,
    RE_SPACE_NL,
    RE_NEWLINES
)


# Функции очистки (функции независимы, text -> text | None (исправление/выброс))
# unicode_nfc - приводит текст к Unicode-форме NFC (Normalization Form Composed).
def unicode_nfc(text: str) -> str | None:
    t = unicodedata.normalize("NFC", text)
    return t if t.strip() else None

# normalize_newlines — приводит все варианты перевода строки к \n: \r\n и \r → \n. Нужен первым шагом, иначе space_nl/newlines не увидят \r\n.
def normalize_newlines(text: str) -> str | None:
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    return t if t.strip() else None

# spacelike — заменяет юникод-пробелы на обычный " " (не удаляет, а именно заменяет). Нужен потому, что RE_SPACES ([ \t]+) не видит \u00A0 и компанию, и они «выживают» после spaces
def spacelike(text: str, pattern: re.Pattern[str] = RE_SPACELIKE) -> str | None:
    t = pattern.sub(" ", text)
    return t if t.strip() else None

# spaces — схлопывает [ \t]+ в один " ". Только пробелы и табы, переводы строк не трогает (это space_nl/newlines).
def spaces(text: str, pattern: re.Pattern[str] = RE_SPACES) -> str | None:
    t = pattern.sub(" ", text)
    return t if t.strip() else None

# space_nl — убирает пробелы вокруг перевода строки: " *\n *" → "\n". Только пробелы (" "), не табы.
def space_nl(text: str, pattern: re.Pattern[str] = RE_SPACE_NL) -> str | None:
    t = pattern.sub("\n", text)
    return t if t.strip() else None

# newlines — схлопывает 3 и более переводов строки в 2 (\n\n). Оставляет ровно одну пустую строку между абзацами.
def newlines(text: str, pattern: re.Pattern[str] = RE_NEWLINES) -> str | None:
    t = pattern.sub("\n\n", text)
    return t if t.strip() else None