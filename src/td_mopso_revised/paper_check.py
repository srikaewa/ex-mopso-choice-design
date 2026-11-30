"""Fail if the abstract, results, discussion or conclusion contain numbers not produced by generated macros."""
from __future__ import annotations

import re
import sys
from pathlib import Path

_NUM = re.compile(r"(?<![A-Za-z\\])\d+(?:[.,]\d+)*")


def _strip(text: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)  # comments
    text = re.sub(r"\\(?:cite[a-z]*|citep|citet|ref|eqref|label|input|includegraphics|url|href)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", text)
    return text


def _regions(tex: str) -> list[str]:
    out = []
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    if m:
        out.append(m.group(1))
    m = re.search(r"\\section\{Results\}(.*?)(?=\\appendix|\\bibliographystyle|\Z)", tex, flags=re.S)
    if m:
        out.append(m.group(1))
    return out


def check(tex: str, macros: str, allow: set[str]) -> list[str]:
    """Return one message per disallowed numeric literal. Macro values are allowed implicitly because
    macro usage like \\RHvUrban{} contains no digits in the source."""
    problems = []
    for region in _regions(tex):
        for i, line in enumerate(_strip(region).splitlines()):
            for num in _NUM.findall(line):
                if num not in allow and num.replace(",", "") not in allow and num.rstrip(".,") not in allow:
                    problems.append(f"line {i + 1} of region: {num}")
    return problems


def main(argv: list[str] | None = None) -> int:
    a = sys.argv[1:] if argv is None else argv
    tex, macros, allow_path = (Path(x) for x in a)
    allow = {l.strip() for l in allow_path.read_text().splitlines() if l.strip() and not l.startswith("#")}
    problems = check(tex.read_text(), macros.read_text(), allow)
    for p in problems:
        print(p)
    print(f"{len(problems)} numeric literal(s) outside generated macros")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
