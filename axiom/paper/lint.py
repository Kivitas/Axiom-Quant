"""The 'no hand-typed numbers' linter for paper prose.

Prose (template text outside ``{{...}}`` directives, plus spec-supplied captions and table text) may not contain
numeric literals or spelled-out quantities unless the paper spec whitelists them explicitly (years, equation
constants).  It also refuses citation-looking text ("et al.", "(Name, 2019)") outside ``{{unv:...}}`` because
literature claims cannot be verified here and must be rendered with the UNVERIFIED marker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER_WORDS = (
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
    "nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion dozen half twice "
    "double triple percent quarter"
).split()
_WORD = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.I)
_NUM = re.compile(r"(?<![\w.\\])(\d+(?:[.,]\d+)*)")
_CITE_LIKE = re.compile(r"\bet al\b|\([A-Z][A-Za-z\-]+(?: and [A-Z][A-Za-z\-]+)?,? (?:19|20)\d\d[a-z]?\)")
_MATH = re.compile(r"\$\$.*?\$\$|\$[^$]*\$|\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", re.S)
_NONPROSE_ARGS = re.compile(
    r"\\(?:label|ref|cite|includegraphics|usepackage|documentclass|input|url|href)(?:\[[^\]]*\])?\{[^}]*\}"
)
_ENV = re.compile(r"\\(?:begin|end)\{[^}]*\}")
_CMD = re.compile(r"\\[A-Za-z]+\*?")
_OPT = re.compile(r"(?<=\\item)\s*\[[^\]]*\]")


@dataclass
class Violation:
    where: str
    token: str
    kind: str
    context: str

    def __str__(self) -> str:
        return f"{self.where}: {self.kind} {self.token!r} in ...{self.context}..."


def _ctx(text: str, pos: int) -> str:
    return text[max(0, pos - 25) : pos + 25].replace("\n", " ")


def lint_text(
    text: str,
    where: str,
    allowed_prose: set[str],
    allowed_math: set[str],
    allowed_words: set[str],
    *,
    plain: bool = False,
) -> list[Violation]:
    """Return violations in ``text``.  ``plain=True`` means the text is not LaTeX (spec captions, table cells)."""
    out: list[Violation] = []
    text = re.sub(r"(?m)(?<!\\)%.*$", "", text)  # comments
    if not plain:
        for m in _MATH.finditer(text):
            body = _CMD.sub(" ", m.group(0))
            for n in _NUM.finditer(body):
                if n.group(1) not in allowed_math:
                    out.append(Violation(where, n.group(1), "number in math", _ctx(m.group(0), n.start())))
        text = _MATH.sub(" MATH ", text)
        text = _NONPROSE_ARGS.sub(" ", text)
        text = _ENV.sub(" ", text)
        text = _CMD.sub(" ", text)
    for n in _NUM.finditer(text):
        if n.group(1) not in allowed_prose:
            out.append(Violation(where, n.group(1), "bare number", _ctx(text, n.start())))
    for w in _WORD.finditer(text):
        if w.group(1).lower() not in allowed_words:
            out.append(Violation(where, w.group(1), "number word", _ctx(text, w.start())))
    for c in _CITE_LIKE.finditer(text):
        out.append(Violation(where, c.group(0), "citation-like text outside {{unv:...}}", _ctx(text, c.start())))
    return out
