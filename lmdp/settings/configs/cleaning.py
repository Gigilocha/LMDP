from pydantic import BaseModel


# Конфиг правил очистки текста
class RuleConfig(BaseModel):
    enabled: bool = True
    model_config = {"extra": "allow"} # Дополнительные параметры конкретных правил (max_run, min_confidence и т.д.)

class ProseRules(BaseModel):
    model_config = {"extra": "forbid"}

    make_min_length: RuleConfig | None=None
    normalize_newlines: RuleConfig | None = None
    fix_encoding: RuleConfig | None = None
    unicode_nfc: RuleConfig | None = None
    strip_control: RuleConfig | None = None
    strip_html: RuleConfig | None = None
    spacelike: RuleConfig | None = None
    spaces: RuleConfig | None = None
    space_nl: RuleConfig | None = None
    newlines: RuleConfig | None = None
    drop_empty_brackets: RuleConfig | None = None
    drop_empty_quotes: RuleConfig | None = None
    collapse_repeats: RuleConfig | None = None
    language_id: RuleConfig | None = None
    quality: RuleConfig | None = None

class CodeRules(BaseModel):
    model_config = {"extra": "forbid"}

    make_min_length: RuleConfig | None = None
    code_quality: RuleConfig | None = None
    foreign_comments: RuleConfig | None = None
    python_syntax: RuleConfig | None = None
    normalize_newlines: RuleConfig | None = None
    unicode_nfc: RuleConfig | None = None
    strip_control: RuleConfig | None = None

class CleaningConfig(BaseModel):
    model_config = {"extra": "forbid"}

    # опционально: стадия может не определять code_rules
    prose_rules: ProseRules | None = None
    code_rules: CodeRules | None = None