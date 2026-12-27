import io
import tokenize
import unicodedata


# Буква латиницы, кириллицы или греческая (α, λ в формулах)
def is_known_letter(char: str) -> bool:
    return char.isascii() or unicodedata.name(char, "").startswith(("LATIN", "CYRILLIC", "GREEK"))


# Удаляет из Python-кода комментарии на других языках. Строки и докстринги не трогает
def foreign_comments(text: str, max_foreign_ratio: float = 0.2) -> str:
    if text.isascii():
        return text

    found: list[tuple[int, int]] = []  # (номер строки, позиция начала комментария)
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type != tokenize.COMMENT:
                continue
            letters = [c for c in token.string if c.isalpha()]
            foreign = sum(not is_known_letter(c) for c in letters)
            if letters and foreign / len(letters) > max_foreign_ratio:
                found.append(token.start)
    except (tokenize.TokenError, SyntaxError):
        pass  # файл не разбирается до конца (например, Python 2): убираем то, что успели найти

    if not found:
        return text

    lines: list[str | None] = text.split("\n")
    for row, column in found:
        rest = lines[row - 1][:column].rstrip()
        lines[row - 1] = rest if rest else None  # строка только из комментария удаляется целиком
    return "\n".join(line for line in lines if line is not None)
