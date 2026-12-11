"""Build the interactive book: src/chapters/*.html -> index.html (one self-contained page).

    python docs/book/build.py            # writes docs/book/index.html
    python docs/book/build.py --print    # also writes docs/book/print.html (all chapters visible, for the PDF)

Chapter files start with a JSON comment:  <!--{"id": "python", "title": "...", "part": "...", "blurb": "..."}-->
and may use these shorthands (one per line):
    @@code <lang> [file label]   ... raw code ...   @@end
    @@walk <title>   >>> code   explanation html   >>> code   explanation   @@end      (beginner line-by-line)
    @@res <title>   @@v <youtube id> | <title> | <who/why>   @@d <url> | <title> | <why>   @@end
    @@co <kind> <label>   ... html ...   @@end        kinds: analogy history project honest tip newbie
    @@new ... @@end  /  @@pro ... @@end                content shown only in one reading mode
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

PY_KW = set("""False None True and as assert async await break class continue def del elif else except finally for from
global if import in is lambda nonlocal not or pass raise return try while with yield match case""".split())
PY_BI = set("""print len range dict list set tuple str int float bool open sum min max sorted enumerate zip map filter any
all isinstance getattr setattr super round abs next iter type object self""".split())
SQL_KW = set("""SELECT FROM WHERE GROUP BY ORDER JOIN USING ON AS CREATE OR REPLACE VIEW WITH CASE WHEN THEN END MAX SUM AVG
COUNT AND IN NOT NULL DESC ASC OVER PARTITION DENSE_RANK USE CATALOG IDENTIFIER INSERT INTO VALUES UPDATE SET DELETE
TABLE SCHEMA VERSION OF OPTIMIZE ALTER CLUSTER MERGE MATCHED LIMIT DISTINCT""".split())

TOKEN = re.compile(r"""(?P<c>\#[^\n]*|--[^\n]*)|(?P<s>[rbf]?(?:\"\"\"[\s\S]*?\"\"\"|'[^'\n]*'|"[^"\n]*"))|(?P<d>@[\w.]+)|(?P<n>\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|(?P<w>[A-Za-z_]\w*)|(?P<o>[\s\S])""")


def highlight(code: str, lang: str) -> str:
    out = []
    for m in TOKEN.finditer(code):
        kind, text = m.lastgroup, m.group()
        e = html.escape(text, quote=False)
        if kind == "c":
            if text.startswith("--") and lang not in ("sql",):
                out.append(e if lang != "bash" else e)
                continue
            if text.startswith("#") and lang == "sql":
                out.append(e); continue
            out.append(f'<span class="tk-c">{e}</span>')
        elif kind == "s":
            out.append(f'<span class="tk-s">{e}</span>')
        elif kind == "d" and lang == "python":
            out.append(f'<span class="tk-d">{e}</span>')
        elif kind == "n":
            out.append(f'<span class="tk-n">{e}</span>')
        elif kind == "w":
            if lang == "python" and text in PY_KW:
                out.append(f'<span class="tk-k">{e}</span>')
            elif lang == "python" and text in PY_BI:
                out.append(f'<span class="tk-b">{e}</span>')
            elif lang == "sql" and text.upper() in SQL_KW:
                out.append(f'<span class="tk-k">{e}</span>')
            elif lang in ("python", "js") and code[m.end():m.end() + 1] == "(":
                out.append(f'<span class="tk-f">{e}</span>')
            elif lang in ("bash", "yaml") and text in ("python", "pip", "git", "databricks", "streamlit", "docker", "mlflow",
                                                      "source", "cd", "bash", "export", "curl", "java", "brew"):
                out.append(f'<span class="tk-k">{e}</span>')
            else:
                out.append(e)
        else:
            out.append(e)
    return "".join(out)


def code_html(code: str, lang: str, label: str) -> str:
    code = code.strip("\n")
    hl = highlight(code, lang)
    lines = "".join(f'<span class="l">{ln}</span>' for ln in hl.split("\n"))
    return (f'<div class="code"><div class="bar"><span>{html.escape(label or lang)}</span><span class="grow"></span>'
            f'<button class="copy" type="button">Copy</button></div><pre>{lines}</pre></div>')


def walk_html(title: str, body: str) -> str:
    parts = re.split(r"^>>> ?", body, flags=re.M)
    rows = []
    for p in parts[1:]:
        code, _, ex = p.partition("\n:: ")
        if not _:
            code, _, ex = p.partition("\n::\n")
        code = code.rstrip("\n")
        rows.append(f'<div class="row"><pre>{highlight(code, "python")}</pre><div class="ex">{ex.strip()}</div></div>')
    return (f'<div class="walk new-only"><div class="head">Line by line: {html.escape(title)}</div>{"".join(rows)}</div>')


ICON_PLAY = '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>'
ICON_DOC = '<svg viewBox="0 0 24 24"><path d="M6 2h9l5 5v15H6zM14 3v5h5"/></svg>'


def res_html(title: str, body: str) -> str:
    items = []
    for line in body.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        kind, rest = line[:4], line[4:].strip()
        f = [x.strip() for x in rest.split("|")]
        if kind == "@@v ":
            vid, t, why = (f + ["", ""])[:3]
            url = vid if vid.startswith("http") else f"https://www.youtube.com/watch?v={vid}"
            items.append(f'<a class="vid" href="{url}" target="_blank" rel="noopener"><span class="ic">{ICON_PLAY}</span>'
                         f'<span><b>{html.escape(t)}</b><span>{why}</span></span></a>')
        elif kind == "@@d ":
            url, t, why = (f + ["", ""])[:3]
            items.append(f'<a class="doc" href="{url}" target="_blank" rel="noopener"><span class="ic">{ICON_DOC}</span>'
                         f'<span><b>{html.escape(t)}</b><span>{why}</span></span></a>')
    return (f'<div class="res"><h3>{html.escape(title)}</h3><div class="sub">Videos open on YouTube. Each one was '
            f'checked to exist when this book was written.</div><div class="list">{"".join(items)}</div></div>')


CO_ICON = {
    "analogy": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 18h6M10 22h4M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2z"/></svg>',
    "history": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    "project": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 7h18v13H3zM8 7V4h8v3"/></svg>',
    "honest": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3l10 18H2zM12 10v5M12 18v.5"/></svg>',
    "tip": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 12l5 5L20 7"/></svg>',
    "newbie": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19V5a2 2 0 0 1 2-2h12v18H6a2 2 0 0 1-2-2zM8 7h6"/></svg>',
}


def img_html(path: str, caption: str) -> str:
    import base64
    f = SRC / "img" / path
    data = base64.b64encode(f.read_bytes()).decode()
    mime = "image/jpeg" if f.suffix in (".jpg", ".jpeg") else "image/png"
    return (f'<figure><img src="data:{mime};base64,{data}" alt="{html.escape(caption)}" '
            f'style="width:100%;border-radius:14px;border:1px solid var(--line)"><figcaption>{caption}</figcaption></figure>')


def expand(text: str) -> str:
    text = re.sub(r"^@@img (\S+) \| (.*)$", lambda m: img_html(m.group(1), m.group(2).strip()), text, flags=re.M)
    text = re.sub(r"^@@code (\w+)(?: (.*))?\n([\s\S]*?)^@@end\s*$",
                  lambda m: code_html(m.group(3), m.group(1), (m.group(2) or "").strip()), text, flags=re.M)
    text = re.sub(r"^@@walk (.*)\n([\s\S]*?)^@@end\s*$", lambda m: walk_html(m.group(1).strip(), m.group(2)), text, flags=re.M)
    text = re.sub(r"^@@res (.*)\n([\s\S]*?)^@@end\s*$", lambda m: res_html(m.group(1).strip(), m.group(2)), text, flags=re.M)
    text = re.sub(r"^@@co (\w+) (.*)\n([\s\S]*?)^@@end\s*$",
                  lambda m: f'<div class="co {m.group(1)}"><div class="lab">{CO_ICON[m.group(1)]}{m.group(2).strip()}</div>{m.group(3)}</div>',
                  text, flags=re.M)
    text = re.sub(r"^@@new\n([\s\S]*?)^@@end\s*$",
                  lambda m: f'<div class="new-only"><span class="modebadge">New to code</span>{m.group(1)}</div>', text, flags=re.M)
    text = re.sub(r"^@@pro\n([\s\S]*?)^@@end\s*$",
                  lambda m: f'<div class="pro-only"><span class="modebadge">For experienced readers</span>{m.group(1)}</div>', text, flags=re.M)
    return text


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:48]


def load_chapters():
    chs = []
    for f in sorted((SRC / "chapters").glob("*.html")):
        raw = f.read_text()
        m = re.match(r"<!--(\{.*?\})-->\n", raw, flags=re.S)
        meta = json.loads(m.group(1))
        body = expand(raw[m.end():])
        heads = []
        def add_id(mm):
            title = re.sub(r"<[^>]+>", "", mm.group(2))
            hid = f'{meta["id"]}-{slug(title)}'
            heads.append((hid, title))
            return f'<h2{mm.group(1)} id="{hid}">{mm.group(2)}</h2>'
        body = re.sub(r"<h2([^>]*)>(.*?)</h2>", add_id, body)
        chs.append(dict(meta=meta, body=body, heads=heads))
    return chs


def build(print_mode: bool = False) -> str:
    chs = load_chapters()
    numbered = [c for c in chs if c["meta"].get("num") is not None]
    toc, last_part = [], None
    for c in chs:
        m = c["meta"]
        if m.get("part") and m["part"] != last_part:
            toc.append(f'<div class="part">{html.escape(m["part"])}</div>')
            last_part = m["part"]
        n = m.get("num")
        toc.append(f'<a href="#{m["id"]}" data-ch="{m["id"]}"><span class="n">{"" if n is None else n}</span>{html.escape(m["toc"] if "toc" in m else m["title"])}</a>')
        if c["heads"]:
            toc.append(f'<div class="sub" data-for="{m["id"]}" hidden>' +
                       "".join(f'<a href="#{h}">{html.escape(t)}</a>' for h, t in c["heads"]) + "</div>")
    sections = []
    for i, c in enumerate(chs):
        m = c["meta"]
        prev = chs[i - 1]["meta"] if i > 0 else None
        nxt = chs[i + 1]["meta"] if i + 1 < len(chs) else None
        pager = '<div class="pager">'
        if prev:
            pager += f'<a href="#{prev["id"]}"><small>Previous</small><b>{html.escape(prev["title"])}</b></a>'
        if nxt:
            pager += f'<a class="nx" href="#{nxt["id"]}"><small>Next</small><b>{html.escape(nxt["title"])}</b></a>'
        pager += "</div>"
        opener = ""
        if not m.get("cover"):
            chips = "".join(f'<span class="chip">{html.escape(x)}</span>' for x in m.get("chips", []))
            kicker = f'Chapter {m["num"]}' if m.get("num") is not None else m.get("kicker", "")
            opener = (f'<header class="opener"><div class="wrap"><div class="kicker">{kicker}'
                      f'{" · " + html.escape(m["part"]) if m.get("part") else ""}</div><h1>{html.escape(m["title"])}</h1>'
                      f'<p class="blurb">{m.get("blurb", "")}</p><div class="meta">{chips}</div></div></header>')
        sections.append(f'<section class="chapter" id="{m["id"]}" data-title="{html.escape(m["title"])}">{opener}'
                        f'{c["body"]}{pager}</section>')
    tpl = (SRC / "template.html").read_text()
    out = (tpl.replace("{{CSS}}", (SRC / "book.css").read_text())
              .replace("{{JS}}", (SRC / "book.js").read_text())
              .replace("{{TOC}}", "\n".join(toc))
              .replace("{{CHAPTERS}}", "\n".join(sections))
              .replace("{{BODYCLASS}}", "print" if print_mode else ""))
    return out


if __name__ == "__main__":
    (ROOT / "index.html").write_text(build(False))
    print("wrote", ROOT / "index.html", f"{(ROOT / 'index.html').stat().st_size / 1024:.0f} KB")
    if "--print" in sys.argv:
        (ROOT / "print.html").write_text(build(True))
        print("wrote", ROOT / "print.html")
