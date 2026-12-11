"""Custom CSS and small HTML helpers for the Streamlit interface."""
from __future__ import annotations

from html import escape

NAVY = "#0B1B3A"
BLUE = "#2F6FED"
COLORS = {"E": "#2F6FED", "C": "#0F9D8F", "S": "#7C5CE6"}

LOGO_SVG = (
    '<svg width="{s}" height="{s}" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="pgg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#5B9BFF"/>'
    '<stop offset="1" stop-color="#2F6FED"/></linearGradient></defs>'
    '<path d="M24 3 L41 9.5 V22 C41 33.5 33.5 41.5 24 45 C14.5 41.5 7 33.5 7 22 V9.5 Z" fill="url(#pgg)"/>'
    '<path d="M18 21 L30 17.5 L26.5 30 Z" stroke="#fff" stroke-width="1.7" fill="rgba(255,255,255,.16)" stroke-linejoin="round"/>'
    '<circle cx="18" cy="21" r="3.2" fill="#fff"/><circle cx="30" cy="17.5" r="3.2" fill="#fff"/>'
    '<circle cx="26.5" cy="30" r="3.2" fill="#fff"/></svg>'
)


def logo(size: int = 40) -> str:
    return LOGO_SVG.format(s=size)


def flat(s: str) -> str:
    """Collapse indentation/newlines so Markdown never treats HTML as a code block."""
    return " ".join(line.strip() for line in s.splitlines() if line.strip())


CSS = """
<style>
:root{--navy:#0B1B3A;--navy2:#13264F;--blue:#2F6FED;--blue-soft:#E8EFFD;--text:#0F1B33;--muted:#5B6B8C;
--bg:#F4F6FB;--card:#FFFFFF;--border:#E1E7F3;--ok:#0E8F6F;--warn:#B7791F;--bad:#C0392B;
--cE:#2F6FED;--cC:#0F9D8F;--cS:#7C5CE6}
html,body,[class*="css"],.stApp{font-family:"Segoe UI",Inter,system-ui,-apple-system,Roboto,sans-serif}
.stApp{background:var(--bg)}
.block-container{padding-top:1.6rem;padding-bottom:3rem;max-width:1280px}
h1,h2,h3,h4{color:var(--navy);letter-spacing:-.01em}
header[data-testid="stHeader"]{background:transparent}

/* ---- sidebar ---- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0B1B3A 0%,#10264F 100%)}
[data-testid="stSidebar"] *{color:#DCE6FA}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.12)}
.pg-brand{display:flex;gap:.7rem;align-items:center;padding:.4rem .2rem 1rem}
.pg-brand .t{font-weight:700;font-size:1.18rem;color:#fff;line-height:1.1}
.pg-brand .s{font-size:.72rem;color:#9FB4DD;line-height:1.25;margin-top:2px}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.15rem}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:.55rem .8rem;border-radius:10px;width:100%;
 transition:background .18s ease,transform .18s ease;cursor:pointer}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(255,255,255,.08);transform:translateX(2px)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:rgba(76,141,255,.22);
 box-shadow:inset 3px 0 0 #5B9BFF}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child{display:none}
[data-testid="stSidebar"] [role="radiogroup"] label p{font-weight:500;font-size:.95rem;color:#EAF1FF}
.pg-side-note{font-size:.72rem;color:#8FA5CF;line-height:1.45;padding:.2rem .3rem}

/* ---- cards ---- */
.pg-card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:1.05rem 1.2rem;
 box-shadow:0 1px 2px rgba(11,27,58,.04),0 6px 20px rgba(11,27,58,.04);animation:pgfade .45s ease both}
.pg-card h4{margin:0 0 .35rem;font-size:1.02rem}
.pg-card p{color:var(--muted);font-size:.9rem;line-height:1.5;margin:.2rem 0}
.pg-metric .lbl{font-size:.74rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600}
.pg-metric .val{font-size:2rem;font-weight:700;color:var(--navy);line-height:1.15;margin:.15rem 0}
.pg-metric .sub{font-size:.8rem;color:var(--muted)}
.pg-metric .bar{height:6px;border-radius:99px;background:#EDF1F9;margin-top:.55rem;overflow:hidden}
.pg-metric .bar>span{display:block;height:100%;border-radius:99px;animation:pgbar .9s ease both}
.pg-metric.small .val{font-size:1.45rem}
.pg-hero{background:radial-gradient(1200px 400px at 85% -20%,rgba(91,155,255,.45),transparent 60%),
 linear-gradient(135deg,#0B1B3A 0%,#16337A 100%);border-radius:20px;padding:1.8rem 2rem;color:#fff;
 box-shadow:0 12px 40px rgba(11,27,58,.25);animation:pgfade .5s ease both}
.pg-hero h1{color:#fff;margin:.2rem 0 .1rem;font-size:2.1rem}
.pg-hero .sub{color:#B6C8EE;font-size:1.05rem;margin-bottom:.7rem}
.pg-hero p{color:#D3DFF7;max-width:62ch;line-height:1.6;font-size:.95rem}
.pg-hero-head{display:flex;gap:1rem;align-items:center}
.pg-tag{display:inline-block;padding:.18rem .6rem;border-radius:99px;font-size:.72rem;font-weight:600;
 background:rgba(255,255,255,.14);color:#DCE8FF;margin-right:.35rem}
.pg-chip{display:inline-block;padding:.15rem .6rem;border-radius:99px;font-size:.74rem;font-weight:600}
.pg-chip.ok{background:#E3F6EF;color:#0A6B52}.pg-chip.warn{background:#FFF3DC;color:#8A5A00}
.pg-chip.bad{background:#FDE7E4;color:#9B2C20}.pg-chip.info{background:var(--blue-soft);color:#1E4FBF}
.pg-chip.E{background:#E8EFFD;color:#1E4FBF}.pg-chip.C{background:#DDF4F1;color:#0A6F65}.pg-chip.S{background:#EFEAFD;color:#5A3FC0}
.pg-note{border-left:4px solid var(--blue);background:#EEF3FD;border-radius:10px;padding:.8rem 1rem;
 color:#1B2F5C;font-size:.9rem;line-height:1.5}
.pg-note.warn{border-color:#E8A317;background:#FFF7E6;color:#6B4700}
.pg-note b{color:inherit}
.pg-formula{font-family:"Cambria Math","Latin Modern Math",Georgia,serif;font-size:1.15rem;color:var(--navy);
 background:#F1F5FD;border-radius:12px;padding:.7rem 1rem;display:inline-block}

/* ---- workflow ---- */
.pg-flow{display:grid;grid-template-columns:1fr auto 1.15fr auto 1.5fr auto 1fr auto 1fr;gap:.6rem;align-items:center}
.pg-flow .box{background:#fff;border:1px solid var(--border);border-radius:12px;padding:.6rem .7rem;font-size:.82rem;
 color:var(--navy);text-align:center;box-shadow:0 1px 2px rgba(11,27,58,.05)}
.pg-flow .box small{display:block;color:var(--muted);font-size:.72rem;margin-top:2px}
.pg-flow .col{display:flex;flex-direction:column;gap:.45rem}
.pg-flow .arrow{color:#8FA5CF;font-size:1.3rem;text-align:center}
.pg-flow .box.E{border-top:3px solid var(--cE)}.pg-flow .box.C{border-top:3px solid var(--cC)}
.pg-flow .box.S{border-top:3px solid var(--cS)}.pg-flow .box.F{background:var(--navy);color:#fff}
.pg-flow .box.F small{color:#9FB4DD}
@media (max-width:900px){.pg-flow{grid-template-columns:1fr}.pg-flow .arrow{transform:rotate(90deg)}}

/* ---- files ---- */
.pg-file{display:flex;gap:.8rem;align-items:center;background:#fff;border:1px solid var(--border);border-radius:14px;
 padding:.7rem .9rem;margin:.5rem 0;animation:pgfade .3s ease both}
.pg-file .ext{min-width:46px;height:46px;border-radius:10px;display:flex;align-items:center;justify-content:center;
 font-weight:700;font-size:.78rem;color:#fff}
.pg-file .ext.pdf{background:#D64545}.pg-file .ext.docx{background:#2B6CD4}.pg-file .ext.txt{background:#6B7A99}
.pg-file .meta{flex:1;min-width:0}.pg-file .nm{font-weight:600;color:var(--navy);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pg-file .det{font-size:.8rem;color:var(--muted)}

/* ---- uploader ---- */
[data-testid="stFileUploaderDropzone"]{border:2px dashed #9DB8EE;border-radius:16px;background:#F8FAFF;transition:all .2s}
[data-testid="stFileUploaderDropzone"]:hover{background:#EEF4FF;border-color:var(--blue)}

/* ---- passages ---- */
.pg-pass{background:#fff;border:1px solid var(--border);border-radius:12px;padding:.8rem .95rem;font-size:.92rem;
 line-height:1.6;color:#1B2740;height:100%}
.pg-pass mark{background:#FFE9A8;border-radius:3px;padding:0 2px;color:inherit}
.pg-pass .hd{font-size:.72rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-bottom:.3rem}
.stButton>button,.stDownloadButton>button{border-radius:12px;font-weight:600;transition:transform .15s ease,box-shadow .15s}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 6px 16px rgba(47,111,237,.25)}
button[data-baseweb="tab"]{font-weight:600}
@keyframes pgfade{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
@keyframes pgbar{from{width:0}}
@media (max-width:768px){.block-container{padding-left:1rem;padding-right:1rem}.pg-hero{padding:1.3rem 1.2rem}
 .pg-hero h1{font-size:1.6rem}.pg-metric .val{font-size:1.6rem}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
"""


def metric_card(label: str, value: str, sub: str = "", color: str | None = None,
                frac: float | None = None, small: bool = False) -> str:
    bar = ""
    if frac is not None:
        bar = (f'<div class="bar"><span style="width:{max(0, min(1, frac)) * 100:.0f}%;'
               f'background:{color or BLUE}"></span></div>')
    return flat(
        f'<div class="pg-card pg-metric{" small" if small else ""}"><div class="lbl">{escape(label)}</div>'
        f'<div class="val">{value}</div><div class="sub">{sub}</div>{bar}</div>'
    )


def chip(text: str, kind: str = "info") -> str:
    return f'<span class="pg-chip {kind}">{escape(text)}</span>'


def note(text: str, kind: str = "") -> str:
    return f'<div class="pg-note {kind}">{text}</div>'


def file_card(name: str, ext: str, details: str, status: str, kind: str) -> str:
    return flat(
        f'<div class="pg-file"><div class="ext {ext.strip(".")}">{ext.strip(".").upper()}</div>'
        f'<div class="meta"><div class="nm">{escape(name)}</div><div class="det">{escape(details)}</div></div>'
        f'{chip(status, kind)}</div>'
    )
