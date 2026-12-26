"""Markdown con bloques de código resaltados (syntax highlighting)."""
import re
from rich.markdown import Markdown

_FENCE_RE = re.compile(r"^(?P<ind>[ \t]*)(?P<fence>`{3,}|~{3,})(?P<lang>[^\n`]*)\n(?P<body>.*?)^(?P=ind)(?P=fence)[ \t]*$",
                       re.DOTALL | re.MULTILINE)


_CANDIDATES = ("python", "javascript", "typescript", "bash", "json", "html", "css", "sql",
               "yaml", "toml", "c", "cpp", "java", "go", "rust", "diff", "php", "ruby")


def _guess_lang(code: str) -> str:
    try:
        import json
        from pygments.lexers import get_lexer_by_name
        try:
            json.loads(code)
            return "json"
        except Exception:
            pass
        if re.search(r"^(def |class |import |from \w+ import )", code, re.M):
            return "python"
        best, score = "", 0.3
        for n in _CANDIDATES:
            sc = get_lexer_by_name(n).analyse_text(code)
            if sc > score:
                best, score = n, sc
        return best
    except Exception:
        return ""


def _add_langs(text: str) -> str:
    def repl(m):
        if m.group("lang").strip():
            return m.group(0)
        body = m.group("body")
        lang = _guess_lang(body) if len(body.strip()) > 10 else ""
        if not lang:
            return m.group(0)
        return f"{m.group('ind')}{m.group('fence')}{lang}\n{body}{m.group('ind')}{m.group('fence')}"
    try:
        return _FENCE_RE.sub(repl, text)
    except Exception:
        return text


def render_markdown(text: str, light: bool = False) -> Markdown:
    """Crea un Markdown de Rich con tema de código coloreado."""
    return Markdown(_add_langs(text), code_theme="friendly" if light else "monokai")
