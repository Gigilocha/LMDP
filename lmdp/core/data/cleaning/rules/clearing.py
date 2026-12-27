import re
from lmdp.core.data.cleaning.rules.regulars import (
    RE_CONTROL,
    RE_HTML_BLOCKS,
    RE_HTML_COMMENT,
    RE_HTML_TAG,
    RE_EMPTY_BRACKETS,
    RE_EMPTY_QUOTES,
    make_repeats,
)


# fix_encoding — чинит mojibake: когда UTF-8 байты по ошибке прочитали как latin-1 (или cp1252) и получили кракозябры. 
def fix_encoding(text: str) -> str | None:
    for enc in ("cp1252", "latin-1"):
        try:
            fixed = text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if fixed.count("\ufffd") <= text.count("\ufffd"):
            text = fixed
            break
    return text if text.strip() else None

# strip_control — удаляет невидимые/управляющие символы по RE_CONTROL. В отличие от unicode_nfc, тут удаление, а не нормализация.
def strip_control(text: str, pattern: re.Pattern[str] = RE_CONTROL) -> str | None:
    t = pattern.sub("", text)
    return t if t.strip() else None

# strip_html — удаляет HTML: сначала <script>/<style> целиком (с содержимым), потом комментарии, потом сами теги. Содержимое тегов остаётся.
def strip_html(
    text: str,
    blocks: re.Pattern[str] = RE_HTML_BLOCKS,
    comments: re.Pattern[str] = RE_HTML_COMMENT,
    tags: re.Pattern[str] = RE_HTML_TAG,
) -> str | None:

    t = blocks.sub("", text)
    t = comments.sub("", t)
    t = tags.sub("", t)
    return t if t.strip() else None

# drop_empty_brackets — удаляет пустые скобки (), [], {} (с пробелами внутри), но не трогает, если скобка прилипла к слову: print() остаётся.
def drop_empty_brackets(text: str, pattern: re.Pattern[str] = RE_EMPTY_BRACKETS) -> str | None:
    t = pattern.sub("", text)
    return t if t.strip() else None

# drop_empty_quotes — удаляет пустые парные кавычки... В отличие от скобок, здесь нет (?<!\\w) — кавычки удаляются всегда...
def drop_empty_quotes(text: str, pattern: re.Pattern[str] = RE_EMPTY_QUOTES) -> str | None:
    t = pattern.sub("", text)
    return t if t.strip() else None

# collapse_repeats — сжимает серии одинаковых знаков [.,!?;:-—–=*_~] до max_run подряд...
def collapse_repeats(text: str, max_run: int = 3) -> str | None:
    pat = make_repeats(max_run)
    t = pat.sub(lambda m: m.group(1) * max_run, text)
    return t if t.strip() else None
