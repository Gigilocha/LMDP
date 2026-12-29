from lmdp.settings.env import get_env_settings
from functools import lru_cache


# Загрузка сторонних моделей для фильтрации и их функции
@lru_cache(maxsize=1)
def _load_model():
    '''
    Ленивая загрузка fasttext-модели (lru_cache, maxsize=1) — файл читается
    один раз за процесс. Путь берётся из окружения: FASTTEXT_LANG_MODEL.
    '''
    import fasttext  # импорт здесь: пакет нужен только если включён language_id

    env = get_env_settings()
    path = env.fasttext_lang_model
    if not path:
        raise RuntimeError("FASTTEXT_LANG_MODEL is not set in .env")
    if not path.exists():
        raise RuntimeError(f"FASTTEXT model not found: {path}")
    return fasttext.load_model(str(path))

# Определяет язык текста: (язык, уверенность)
def detect(text: str) -> tuple[str, float]:
    # текст без букв (цифры, пунктуация) модели не отдаём
    if not any(c.isalpha() for c in text):
        return "", 0.0

    model = _load_model()
    # model.predict падает на NumPy 2, поэтому зовём то, что лежит под ним.
    # Ему нужна одна строка с \n в конце, возвращает список пар (вероятность, метка)
    line = text.replace("\n", " ") + "\n"
    predictions = model.f.predict(line, 1, 0.0, "strict")
    if not predictions:
        return "", 0.0

    prob, label = predictions[0]
    return label.removeprefix("__label__"), float(prob)