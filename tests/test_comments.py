from lmdp.core.data.cleaning.rules.comments import foreign_comments
from lmdp.core.data.cleaning.rules.filtration import code_quality, python_syntax

CODE = """def f(x):
    # 计算结果
    y = x + 1  # прибавляем единицу
    s = "# 这不是注释"
    return y  # 返回
"""


def test_only_foreign_comments_are_removed():
    assert foreign_comments(CODE) == """def f(x):
    y = x + 1  # прибавляем единицу
    s = "# 这不是注释"
    return y
"""


def test_broken_file_does_not_crash():
    assert foreign_comments('x = """ 注释') == 'x = """ 注释'


def test_russian_comments_do_not_drop_file():
    text = "# считаем сумму всех элементов списка и возвращаем результат\\n" * 5 + "y = sum([x * (x + 1) for x in (1, 2)])\\n" * 3
    assert code_quality(text) == text


def test_python2_is_dropped():
    assert python_syntax("print item") is None
    assert python_syntax("print(item)") == "print(item)"
