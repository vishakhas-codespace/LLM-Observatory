"""LLM Observatory - Streamlit frontend ("the lens").

Run from the project root:
    streamlit run frontend/app.py

Connects to a backend running at http://127.0.0.1:8000 automatically. To use another URL:
    $env:OBSERVATORY_API_URL = "http://127.0.0.1:8000/analyze"      (PowerShell)

Design idea: the score is a lens. It starts blurred and comes into focus as the
verdicts are tallied, and the same focus ring marks every sentence you inspect.
Streamlit cannot make inline text clickable, so the interactive report is one
self-contained HTML component (components.html); everything else is Streamlit.
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import time
import urllib.request
from typing import Optional, TypedDict

import streamlit as st
import streamlit.components.v1 as components

LOCAL_API_URL = "http://127.0.0.1:8000/analyze"


def _find_api_url() -> Optional[str]:
    """OBSERVATORY_API_URL wins; otherwise use a backend running locally; otherwise demo data."""
    configured = os.getenv("OBSERVATORY_API_URL")
    if configured:
        return None if configured.lower() == "demo" else configured
    try:
        with urllib.request.urlopen(LOCAL_API_URL.replace("/analyze", "/health"), timeout=1) as response:
            return LOCAL_API_URL if response.status == 200 else None
    except OSError:
        return None


API_URL = _find_api_url()  # None -> demo data


# --------------------------------------------------------------------------- #
# Data shapes
# --------------------------------------------------------------------------- #
class EvidenceItem(TypedDict, total=False):
    title: str
    url: str
    domain: str
    snippet: str
    quality: Optional[float]  # 0-1


class ClaimItem(TypedDict, total=False):
    id: str
    text: str
    verdict: str  # supported | partially_supported | conflicting | refuted | unverifiable
    weight: int  # 1, or 2 for high-priority claims
    tag: Optional[str]  # hallucination type, e.g. "contradicted_by_evidence"
    evidence: list[EvidenceItem]
    source_sentence: str  # already in your backend's Claim; needed to find the sentence
    rationale: str  # already in your backend's Verdict


class RunMetrics(TypedDict, total=False):
    latency_s: dict[str, float]
    tokens: int
    cost_usd: float


class Analysis(TypedDict, total=False):
    claims: list[ClaimItem]
    credibility: int  # 0-100, a weighted tally, NOT a probability
    coverage: float  # 0-1, share of checkable claims that were verified
    confidence: str  # low | medium | high
    metrics: RunMetrics
    demo: bool  # frontend-only flag: true while the data is fake


# --------------------------------------------------------------------------- #
# Verdict vocabulary (colour is never the only signal: icon + label + underline)
# --------------------------------------------------------------------------- #
VERDICTS: dict[str, dict] = {
    "supported": {"label": "Supported", "cls": "v-ok", "icon": "check", "rank": 0},
    "partially_supported": {"label": "Partly supported", "cls": "v-mid", "icon": "half", "rank": 2},
    "conflicting": {"label": "Sources conflict", "cls": "v-mid", "icon": "split", "rank": 3},
    "refuted": {"label": "Refuted", "cls": "v-bad", "icon": "cross", "rank": 4},
    "unverifiable": {"label": "Couldn't verify", "cls": "v-none", "icon": "q", "rank": 1},
}
VERDICT_ORDER = ["supported", "partially_supported", "conflicting", "refuted", "unverifiable"]

ICON_PATHS = {
    "check": '<path d="M3.5 8.5l3 3 6-7"/>',
    "cross": '<path d="M4 4l8 8M12 4l-8 8"/>',
    "half": '<circle cx="8" cy="8" r="5.2"/><path d="M8 2.8v10.4a5.2 5.2 0 0 1 0-10.4z" fill="currentColor"/>',
    "split": '<path d="M2.5 8h11M5.5 5l-3 3 3 3M10.5 5l3 3-3 3"/>',
    "q": '<path d="M6 6.2a2.1 2.1 0 1 1 3.2 1.8c-.8.5-1.2.9-1.2 1.8"/><circle cx="8" cy="12.3" r=".5" fill="currentColor"/>',
}


def icon(name: str) -> str:
    return (
        '<svg class="ic" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        f"{ICON_PATHS[name]}</svg>"
    )


def vmeta(verdict: str) -> dict:
    return VERDICTS.get(verdict, VERDICTS["unverifiable"])


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def safe_url(url: str) -> str:
    return url if url.lower().startswith(("http://", "https://")) else "#"


def pretty(tag: str) -> str:
    return tag.replace("_", " ").capitalize()


# --------------------------------------------------------------------------- #
# Text helpers: split the answer into sentences and attach claims to them
# --------------------------------------------------------------------------- #
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(])|\n+")


def split_paragraphs(text: str) -> list[list[str]]:
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return [[s.strip() for s in _SENTENCE_BREAK.split(p.strip()) if s.strip()] for p in paragraphs]


def count_sentences(text: str) -> int:
    return sum(len(p) for p in split_paragraphs(text))


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower()


def attach_claims(
    sentences: list[str], claims: list[ClaimItem]
) -> tuple[dict[int, list[ClaimItem]], list[ClaimItem]]:
    """Map sentence index -> claims. Claims that match no sentence are returned separately."""
    normalised = [_norm(s) for s in sentences]
    by_sentence: dict[int, list[ClaimItem]] = {}
    unmatched: list[ClaimItem] = []
    for claim in claims:
        key = _norm(claim.get("source_sentence") or claim["text"])
        idx = next((i for i, s in enumerate(normalised) if s == key), None)
        if idx is None and key:
            idx = next((i for i, s in enumerate(normalised) if key in s or s in key), None)
        if idx is None:
            unmatched.append(claim)
        else:
            by_sentence.setdefault(idx, []).append(claim)
    return by_sentence, unmatched


def worst(claims: list[ClaimItem]) -> str:
    return max((c["verdict"] for c in claims), key=lambda v: vmeta(v)["rank"])


# --------------------------------------------------------------------------- #
# Fake data. Everything the UI shows comes from analyse() -> demo_analyse().
# --------------------------------------------------------------------------- #
SAMPLE_ANSWER = (
    "The Eiffel Tower is in Paris, France. It was completed in 1925 for the World's Fair. "
    "It is about 330 metres tall including its antennas, and it was the tallest man-made "
    "structure in the world until 1930.\n\n"
    "Gustave Eiffel personally designed every detail of the tower. Millions of people visit it "
    "every year, which makes it the most visited monument in the world. Its design was inspired "
    "by a sketch Eiffel made on a train ride. It is repainted roughly every seven years. "
    "It really is a marvel to see in person."
)

WIKI = "https://en.wikipedia.org/wiki/Eiffel_Tower"


def _ev(title: str, url: str, snippet: str, quality: float) -> EvidenceItem:
    domain = re.sub(r"^https?://([^/]+).*$", r"\1", url)
    return {"title": title, "url": url, "domain": domain, "snippet": snippet, "quality": quality}


def _sample_claims() -> list[ClaimItem]:
    return [
        {"id": "c1", "text": "The Eiffel Tower is in Paris, France.",
         "source_sentence": "The Eiffel Tower is in Paris, France.",
         "verdict": "supported", "weight": 1, "tag": None,
         "rationale": "Every source places it on the Champ de Mars in Paris.",
         "evidence": [_ev("Eiffel Tower", WIKI, "A wrought-iron lattice tower standing on the Champ de Mars in Paris.", 0.7)]},
        {"id": "c2", "text": "The Eiffel Tower was completed in 1925.",
         "source_sentence": "It was completed in 1925 for the World's Fair.",
         "verdict": "refuted", "weight": 2, "tag": "contradicted_by_evidence",
         "rationale": "Sources date its completion to 1889, the year of that World's Fair.",
         "evidence": [
             _ev("Eiffel Tower", WIKI, "Built from 1887 to 1889 as the entrance arch to the 1889 World's Fair.", 0.7),
             _ev("Eiffel Tower | Britannica", "https://www.britannica.com/topic/Eiffel-Tower-Paris",
                 "Completed in 1889 for the Exposition Universelle in Paris.", 0.9)]},
        {"id": "c3", "text": "The Eiffel Tower is about 330 metres tall including its antennas.",
         "source_sentence": "It is about 330 metres tall including its antennas, and it was the tallest man-made structure in the world until 1930.",
         "verdict": "supported", "weight": 1, "tag": None,
         "rationale": "Current figures put the full height near 330 metres.",
         "evidence": [_ev("Eiffel Tower", WIKI, "With its antennas the tower now stands roughly 330 metres tall.", 0.7)]},
        {"id": "c4", "text": "The Eiffel Tower was the tallest man-made structure in the world until 1930.",
         "source_sentence": "It is about 330 metres tall including its antennas, and it was the tallest man-made structure in the world until 1930.",
         "verdict": "supported", "weight": 1, "tag": None,
         "rationale": "It held the record until the Chrysler Building opened in 1930.",
         "evidence": [_ev("Eiffel Tower", WIKI, "Held the title of tallest structure until the Chrysler Building was finished in 1930.", 0.7)]},
        {"id": "c5", "text": "Gustave Eiffel personally designed every detail of the tower.",
         "source_sentence": "Gustave Eiffel personally designed every detail of the tower.",
         "verdict": "partially_supported", "weight": 1, "tag": "unsupported_inference",
         "rationale": "His company built it, but the first design came from two of his engineers.",
         "evidence": [_ev("Eiffel Tower", WIKI, "His company designed and built it; the initial design came from engineers Maurice Koechlin and Emile Nouguier.", 0.7)]},
        {"id": "c6", "text": "The Eiffel Tower is the most visited monument in the world.",
         "source_sentence": "Millions of people visit it every year, which makes it the most visited monument in the world.",
         "verdict": "conflicting", "weight": 1, "tag": "unsupported_inference",
         "rationale": "The visitor numbers check out; \"most visited\" depends on how you count.",
         "evidence": [
             _ev("Eiffel Tower", WIKI, "Draws several million visitors a year and is often called the most visited paid monument.", 0.7),
             _ev("List of tourist attractions worldwide", "https://en.wikipedia.org/wiki/List_of_tourist_attractions_worldwide",
                 "Rankings change depending on whether free attractions are included.", 0.7)]},
        {"id": "c7", "text": "Eiffel's design was inspired by a sketch he made on a train ride.",
         "source_sentence": "Its design was inspired by a sketch Eiffel made on a train ride.",
         "verdict": "unverifiable", "weight": 1, "tag": None,
         "rationale": "No source mentions this story.", "evidence": []},
        {"id": "c8", "text": "The Eiffel Tower is repainted roughly every seven years.",
         "source_sentence": "It is repainted roughly every seven years.",
         "verdict": "supported", "weight": 1, "tag": None,
         "rationale": "Maintenance repainting happens about every seven years.",
         "evidence": [_ev("Eiffel Tower", WIKI, "The ironwork is repainted about every seven years to protect it.", 0.7)]},
    ]


def _generic_claims(text: str) -> list[ClaimItem]:
    """Placeholder claims for any other pasted text, so the UI can be explored."""
    pattern = ["supported", "refuted", "partially_supported", "unverifiable", "supported", "conflicting"]
    placeholder = _ev("Demo source (not a real lookup)", "https://example.com",
                      "Placeholder evidence, shown because the backend is not connected.", 0.5)
    claims: list[ClaimItem] = []
    for sentence in (s for para in split_paragraphs(text) for s in para):
        if len(sentence) < 25 or len(sentence.split()) < 5:
            continue
        verdict = pattern[len(claims) % len(pattern)]
        claims.append({
            "id": f"c{len(claims) + 1}", "text": sentence, "source_sentence": sentence,
            "verdict": verdict, "weight": 2 if len(claims) % 4 == 1 else 1,
            "tag": "contradicted_by_evidence" if verdict == "refuted" else None,
            "rationale": "Demo verdict. Nothing was actually checked.",
            "evidence": [] if verdict == "unverifiable" else [dict(placeholder)],  # type: ignore[list-item]
        })
    return claims


def _tally(claims: list[ClaimItem]) -> tuple[int, float, str]:
    """Same idea as the backend's formula 1.0: weighted average of verdict values."""
    value = {"supported": 1.0, "partially_supported": 0.5, "conflicting": 0.5, "refuted": 0.0}
    scored = [c for c in claims if c["verdict"] in value]
    weights = sum(c["weight"] for c in scored)
    credibility = round(100 * sum(c["weight"] * value[c["verdict"]] for c in scored) / weights) if weights else 0
    coverage = len(scored) / len(claims) if claims else 0.0
    confidence = "low" if coverage < 0.5 else ("high" if coverage >= 0.9 else "medium")
    return credibility, coverage, confidence


def demo_analyse(text: str) -> Analysis:
    """Fake analysis. The only source of data while the backend is not wired in."""
    time.sleep(3.4)  # long enough to enjoy the thinking screen
    claims = _sample_claims() if _norm(text) == _norm(SAMPLE_ANSWER) else _generic_claims(text)
    credibility, coverage, confidence = _tally(claims)
    return {
        "claims": claims, "credibility": credibility, "coverage": coverage, "confidence": confidence,
        "metrics": {
            "latency_s": {"understanding": 2.6, "critic": 0.9, "retrieval": 0.7, "verification": 3.1, "scoring": 0.0, "total": 7.4},
            "tokens": 4210, "cost_usd": 0.0021,
        },
        "demo": True,
    }


# --------------------------------------------------------------------------- #
# Real backend (POST /analyze)
# --------------------------------------------------------------------------- #
def from_backend_report(report: dict) -> Analysis:
    verdicts = {v["claim_id"]: v for v in report.get("verdicts", [])}
    evidence_by_id = {e["id"]: e for e in report.get("evidence", [])}
    evidence_by_claim: dict[str, list[dict]] = {}
    for e in report.get("evidence", []):
        evidence_by_claim.setdefault(e["claim_id"], []).append(e)

    claims: list[ClaimItem] = []
    for c in report.get("claims", []):
        if not c.get("checkable", True):
            continue
        v = verdicts.get(c["id"], {})
        picked = [evidence_by_id[i] for i in v.get("evidence_ids", []) if i in evidence_by_id]
        shown = picked or evidence_by_claim.get(c["id"], [])
        claims.append({
            "id": c["id"], "text": c["text"], "source_sentence": c.get("source_sentence") or c["text"],
            "verdict": v.get("verdict", "unverifiable"),
            "weight": 2 if c.get("priority") == "high" else 1,
            "tag": v.get("hallucination_type"), "rationale": v.get("rationale", ""),
            "evidence": [{"title": e["title"], "url": e["url"], "domain": e["domain"],
                          "snippet": e["snippet"], "quality": e.get("quality")} for e in shown],
        })
    score = report.get("score") or {}
    metrics = report.get("metrics") or {}
    return {
        "claims": claims,
        "credibility": int(round(score.get("credibility", 0))),
        "coverage": float(score.get("coverage", 0.0)),
        "confidence": score.get("confidence", "low"),
        "metrics": {"latency_s": metrics.get("agent_latency_s", {}), "tokens": metrics.get("tokens", 0),
                    "cost_usd": metrics.get("cost_usd", 0.0)},
        "demo": False,
    }


def analyse(text: str) -> Analysis:
    if not API_URL:
        return demo_analyse(text)
    body = json.dumps({"mode": "response_verification", "text": text}).encode("utf-8")
    request = urllib.request.Request(API_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return from_backend_report(json.load(response))


# --------------------------------------------------------------------------- #
# Styles (shared tokens + the Streamlit page + the report component)
# --------------------------------------------------------------------------- #
TOKENS_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;1,9..144,400&family=IBM+Plex+Mono:wght@400;500&family=Literata:opsz,wght@7..72,400;7..72,500&display=swap');
:root{
  --night:#070B17; --surface:#0B1124; --raise:#121A33; --line:#222C4A;
  --text:#E8ECF8; --muted:#9AA6C7; --violet:#A78BFA; --cyan:#67E8F9;
  --ok:#4ADE80; --mid:#FBBF24; --bad:#FB7185; --none:#94A3B8;
  --display:'Fraunces',Georgia,serif; --body:'Literata',Georgia,serif;
  --mono:'IBM Plex Mono',ui-monospace,Menlo,Consolas,monospace;
}
.v-ok{--c:var(--ok);--bg:rgba(74,222,128,.13);--bgs:rgba(74,222,128,.27);--ul:solid}
.v-mid{--c:var(--mid);--bg:rgba(251,191,36,.13);--bgs:rgba(251,191,36,.27);--ul:dashed}
.v-bad{--c:var(--bad);--bg:rgba(251,113,133,.14);--bgs:rgba(251,113,133,.29);--ul:wavy}
.v-none{--c:var(--none);--bg:rgba(148,163,184,.12);--bgs:rgba(148,163,184,.25);--ul:dotted}
.chip{display:inline-flex;align-items:center;gap:.4rem;padding:.22rem .65rem;border-radius:999px;border:1px solid var(--c);color:var(--c);background:var(--bg);font-family:var(--mono);font-size:.78rem;line-height:1.3}
.chip.ghost{border-color:var(--line);color:var(--muted);background:transparent}
.ic{flex:none}
"""

PAGE_CSS = """
html{color-scheme:dark}
.stApp{background:radial-gradient(1100px 560px at 88% -8%,rgba(167,139,250,.17),transparent 62%),radial-gradient(800px 480px at -8% 34%,rgba(103,232,249,.07),transparent 58%),var(--night)}
[data-testid="stHeader"]{background:transparent}
footer{visibility:hidden}
.block-container{max-width:1080px;padding-top:1.4rem;padding-bottom:9rem}
.stApp,.stApp p,.stApp li,.stApp label,.stMarkdown{color:var(--text)}
.brand{display:flex;align-items:center;gap:.7rem;font-family:var(--display);font-size:1.25rem}
.brand small{font-family:var(--mono);font-size:.75rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);border-left:1px solid var(--line);padding-left:.7rem}
.eyebrow{font-family:var(--mono);font-size:.78rem;letter-spacing:.16em;text-transform:uppercase;color:var(--cyan);margin:0 0 1rem}
.hero{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,.9fr);gap:30px;align-items:center;min-height:430px;padding:26px 0 6px}
.hero h1{font-family:var(--display);font-weight:400;font-size:clamp(2.3rem,5.2vw,4rem);line-height:1.04;letter-spacing:-.02em;margin:0 0 1.1rem;padding:0}
.hero h1 em{font-style:italic;color:var(--violet)}
.lede{font-family:var(--body);font-size:1.1rem;line-height:1.7;color:#C9D1EA;max-width:46ch;margin:0 0 1.2rem}
.keyrow{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 .4rem}
.hero-lens{justify-self:end;width:min(100%,410px)}
.hero-lens svg{width:100%;height:auto;overflow:visible}
.hl-ring{transform-origin:200px 200px;animation:spin 120s linear infinite}
.hl-glass{animation:pull 8s ease-in-out infinite}
.hl-star{animation:twinkle 4.5s ease-in-out infinite}
.said{margin:26px 0 14px auto;max-width:640px;padding:12px 16px;border:1px solid var(--line);border-radius:14px 14px 4px 14px;background:rgba(18,26,51,.7)}
.said .k{font-family:var(--mono);font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted)}
.said p{margin:.25rem 0 0;font-family:var(--body);color:#C9D1EA;font-size:.98rem;line-height:1.55}
.thinking{display:grid;grid-template-columns:auto 1fr;gap:22px;align-items:center;padding:22px 26px;border:1px solid var(--line);border-radius:18px;background:var(--surface);margin:8px 0 24px}
.think-lens{width:96px;height:96px}
.think-lens .tg{animation:pull 2.6s ease-in-out infinite}
.think-line{font-family:var(--display);font-size:1.4rem;margin:0 0 .7rem}
.agents{list-style:none;margin:0;padding:0;display:grid;gap:.5rem}
.agents li{display:flex;align-items:center;gap:.75rem;font-size:.95rem;color:var(--muted);animation:wake 3.9s infinite;animation-delay:var(--d)}
.agents b{font-family:var(--mono);font-weight:500;font-size:.78rem;letter-spacing:.09em;text-transform:uppercase;color:var(--text);min-width:8.2rem}
.star{flex:none;width:9px;height:9px;border-radius:50%;background:var(--violet);animation:twinkle2 3.9s infinite;animation-delay:var(--d)}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes pull{0%,100%{filter:blur(6px);opacity:.55}50%{filter:blur(0);opacity:1}}
@keyframes twinkle{0%,100%{opacity:.25}50%{opacity:1}}
@keyframes wake{0%,6%{color:var(--muted)}16%,38%{color:var(--text)}58%,100%{color:var(--muted)}}
@keyframes twinkle2{0%,6%{opacity:.3;box-shadow:0 0 0 0 rgba(167,139,250,0)}16%,38%{opacity:1;box-shadow:0 0 12px 3px rgba(167,139,250,.7)}58%,100%{opacity:.3;box-shadow:0 0 0 0 rgba(167,139,250,0)}}
[data-testid="stBottom"],[data-testid="stBottom"]>div,[data-testid="stBottomBlockContainer"]{background:linear-gradient(180deg,rgba(7,11,23,0),#070B17 38%)!important}
[data-testid="stChatInput"],[data-testid="stChatInput"]>div,[data-testid="stChatInput"] div[data-baseweb],[data-testid="stChatInput"] [data-baseweb="textarea"],[data-testid="stChatInput"] [data-baseweb="base-input"]{background:var(--surface)!important;border-color:var(--line)!important}[data-testid="stChatInput"]{border:1px solid var(--line)!important;border-radius:16px!important}[data-testid="stChatInputSubmitButton"]{color:var(--violet)!important;background:transparent!important}
[data-testid="stChatInput"] textarea{background:transparent!important;color:var(--text)!important;font-family:var(--body)!important;font-size:1rem!important}
[data-testid="stChatInput"] textarea::placeholder{color:var(--muted)!important;opacity:1!important}
.stButton>button{background:transparent;color:var(--violet);border:1px solid var(--violet);border-radius:999px;font-family:var(--mono);font-size:.85rem;padding:.4rem 1.1rem}
.stButton>button:hover{background:rgba(167,139,250,.14);color:var(--text);border-color:var(--violet)}
.stButton>button:focus-visible{outline:2px solid var(--cyan);outline-offset:2px}
@media (max-width:820px){.hero{grid-template-columns:1fr;min-height:0}.hero-lens{justify-self:center;width:230px;order:-1}.thinking{grid-template-columns:1fr}.brand small{display:none}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}.agents li{color:var(--text)}.star{opacity:1}}
"""

REPORT_CSS = """
*{box-sizing:border-box}
:root{color-scheme:dark}
html,body{margin:0;background:transparent;color:var(--text);font-family:var(--body)}
[hidden]{display:none!important}
.report{background:var(--surface);border:1px solid var(--line);border-radius:20px;padding:26px 28px 22px;max-width:1040px;margin:0 auto}
.k{font-family:var(--mono);font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);margin:0 0 .5rem;font-weight:400}
.top{display:grid;grid-template-columns:auto 1fr;gap:8px 30px;align-items:center;padding-bottom:20px;border-bottom:1px solid var(--line)}
.lens{width:176px;height:176px;animation:focus 1.4s cubic-bezier(.2,.7,.2,1) both}
.lens .track{fill:none;stroke:#1A2342;stroke-width:9}
.lens .arc{fill:none;stroke:url(#arcg);stroke-width:9;stroke-linecap:round;stroke-dasharray:490.1;stroke-dashoffset:var(--off);transform:rotate(-90deg);transform-origin:100px 100px;animation:draw 1.6s .15s cubic-bezier(.2,.7,.2,1) both}
.lens .ticks line{stroke:#34406A;stroke-width:1.4}
.lens .ticks line.major{stroke:#5461A0}
.lens .glass{fill:url(#glass);stroke:#2B3760;stroke-width:1}
@keyframes focus{from{filter:blur(9px);opacity:.3}to{filter:blur(0);opacity:1}}
@keyframes draw{from{stroke-dashoffset:490.1}to{stroke-dashoffset:var(--off)}}
.big{font-family:var(--mono);font-size:3.4rem;line-height:1;margin:.1rem 0 .8rem;font-weight:500;animation:focus 1.2s .1s both}
.of{font-size:1.1rem;color:var(--muted);margin-left:.3rem}
.facts{display:flex;flex-wrap:wrap;gap:8px 30px;margin:0 0 .8rem}
.facts dt{font-family:var(--mono);font-size:.75rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
.facts dd{margin:.2rem 0 0;font-family:var(--mono);font-size:1rem}
.dots{letter-spacing:.2em;color:var(--violet);margin-left:.4rem}
.note{font-size:.9rem;color:var(--muted);margin:0;max-width:46ch;line-height:1.5}
.demo-badge{display:inline-block;margin-top:10px;padding:.22rem .65rem;border:1px dashed var(--violet);color:var(--violet);font-family:var(--mono);font-size:.75rem;border-radius:6px}
.tally{grid-column:1/-1;display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.grid{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:30px;padding-top:22px}
.text{font-size:1.14rem;line-height:2.1;margin:0 0 1rem;font-weight:400}
.sent{position:relative;background:var(--bg);border-radius:5px;padding:.12em .3em;margin:0 .05em;cursor:pointer;text-decoration:underline;text-decoration-color:var(--c);text-decoration-style:var(--ul);text-decoration-thickness:2px;text-underline-offset:.3em;-webkit-box-decoration-break:clone;box-decoration-break:clone;transition:box-shadow .2s,background .2s;animation:rise .55s both;animation-delay:calc(var(--i)*70ms)}
.sent:hover{box-shadow:0 0 0 1px var(--c),0 0 20px -4px var(--c)}
.sent:focus-visible{outline:2px solid var(--cyan);outline-offset:3px}
.sent[aria-pressed="true"]{background:var(--bgs);box-shadow:0 0 0 1.5px var(--c),0 0 24px -4px var(--c)}
.mk{display:inline-flex;vertical-align:.1em;align-items:center;justify-content:center;width:1.15em;height:1.15em;margin-right:.35em;border-radius:50%;border:1.5px solid var(--c);color:var(--c);background:rgba(7,11,23,.55)}
.mk .ic{width:.74em;height:.74em}
.plain{color:var(--muted)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.also{margin-top:4px}
.also .text{font-size:1rem;line-height:2.2}
@keyframes rise{from{opacity:0;filter:blur(4px)}to{opacity:1;filter:blur(0)}}
.panel{position:sticky;top:14px;align-self:start;max-height:640px;overflow:auto;padding:18px 18px 6px;border:1px solid var(--line);border-left:3px solid var(--violet);border-radius:14px;background:var(--raise)}
.quote{margin:0 0 12px;padding:0;font-style:italic;font-size:.98rem;line-height:1.6;color:var(--text)}
.claims{list-style:none;margin:0;padding:0}
.claim{padding:14px 0;border-top:1px solid var(--line)}
.claim:first-child{border-top:0;padding-top:4px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}
.claimtext{margin:0 0 6px;font-size:1rem;line-height:1.55}
.why{margin:0 0 10px;color:var(--muted);font-size:.92rem;line-height:1.5}
.ev ul{list-style:none;margin:0;padding:0}
.ev li{padding:6px 0 6px 12px;border-left:2px solid var(--line);margin-bottom:8px}
.ev a{color:var(--cyan);text-underline-offset:3px}
.ev a:focus-visible{outline:2px solid var(--cyan);outline-offset:2px;border-radius:3px}
.dom{font-family:var(--mono);font-size:.75rem;color:var(--muted);margin-left:8px}
.snip{margin:.3rem 0;font-size:.92rem;line-height:1.5;color:#C9D1EA}
.qrow{display:flex;align-items:center;gap:8px;font-family:var(--mono);font-size:.75rem;color:var(--muted)}
.meter{display:inline-flex;gap:3px}
.meter i{width:14px;height:6px;border-radius:2px;background:#25305A}
.meter i.on{background:var(--violet)}
.none{color:var(--muted);font-size:.92rem;margin:0;line-height:1.5}
.metrics{margin-top:22px;border-top:1px solid var(--line);padding-top:14px}
.metrics summary{cursor:pointer;font-family:var(--mono);font-size:.8rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);list-style:none}
.metrics summary::-webkit-details-marker{display:none}
.metrics summary::before{content:"+";display:inline-block;width:1.3em;color:var(--violet)}
.metrics[open] summary::before{content:"\\2013"}
.metrics summary:focus-visible{outline:2px solid var(--cyan);outline-offset:4px;border-radius:4px}
.mgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin:14px 0 0}
.mgrid dt{font-family:var(--mono);font-size:.75rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
.mgrid dd{margin:.2rem 0 0;font-family:var(--mono);font-size:1.5rem}
.lat{list-style:none;margin:.6rem 0 0;padding:0;font-family:var(--mono);font-size:.78rem;color:var(--muted);line-height:1.8}
.lat b{font-weight:400;color:var(--text)}
@media (max-width:820px){.top{grid-template-columns:1fr;justify-items:start}.grid{grid-template-columns:1fr}.panel{position:static;max-height:none}.mgrid{grid-template-columns:1fr}.report{padding:18px 16px}.lens{width:150px;height:150px}.big{font-size:2.8rem}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
"""

REPORT_JS = """
(function(){
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var sents = document.querySelectorAll('.sent');
  var details = document.querySelectorAll('.detail');
  var panel = document.getElementById('panel');
  function select(id, userMoved){
    sents.forEach(function(s){ s.setAttribute('aria-pressed', s.dataset.g === id ? 'true' : 'false'); });
    details.forEach(function(d){ d.hidden = (d.id !== 'd-' + id); });
    panel.scrollTop = 0;
    if (userMoved && window.matchMedia('(max-width: 820px)').matches) {
      panel.scrollIntoView({behavior: reduce ? 'auto' : 'smooth', block: 'nearest'});
    }
  }
  sents.forEach(function(s){
    s.addEventListener('click', function(){ select(s.dataset.g, true); });
    s.addEventListener('keydown', function(e){
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(s.dataset.g, true); }
    });
  });
  if (document.body.dataset.first) { select(document.body.dataset.first, false); }
  document.querySelectorAll('[data-count]').forEach(function(el){
    var end = parseFloat(el.dataset.count);
    if (reduce || isNaN(end)) { return; }
    var start = null; el.textContent = '0';
    function step(t){
      if (start === null) { start = t; }
      var p = Math.min(1, (t - start) / 1400), e = 1 - Math.pow(1 - p, 3);
      el.textContent = String(Math.round(end * e));
      if (p < 1) { requestAnimationFrame(step); }
    }
    requestAnimationFrame(step);
  });
})();
"""


# --------------------------------------------------------------------------- #
# HTML builders
# --------------------------------------------------------------------------- #
def _flat(markup: str) -> str:
    """Join lines so Streamlit's markdown parser never mistakes our HTML for a code block."""
    return "".join(line.strip() for line in markup.splitlines())


def lens_svg(score: int) -> str:
    circumference = 2 * math.pi * 78
    offset = round(circumference * (1 - max(0, min(100, score)) / 100), 2)
    ticks = "".join(
        f'<line class="{"major" if i % 5 == 0 else ""}" x1="100" y1="{3 if i % 5 == 0 else 6}" x2="100" y2="11" '
        f'transform="rotate({i * 6} 100 100)"/>'
        for i in range(60)
    )
    return (
        f'<svg class="lens" viewBox="0 0 200 200" role="img" aria-label="Credibility score {score} out of 100">'
        '<defs><linearGradient id="arcg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#A78BFA"/>'
        '<stop offset="1" stop-color="#67E8F9"/></linearGradient>'
        '<radialGradient id="glass" cx="50%" cy="42%" r="60%"><stop offset="0" stop-color="#2A2460"/>'
        '<stop offset="1" stop-color="#0B1124"/></radialGradient></defs>'
        f'<g class="ticks">{ticks}</g>'
        '<circle class="track" cx="100" cy="100" r="78"/>'
        f'<circle class="arc" cx="100" cy="100" r="78" style="--off:{offset}"/>'
        '<circle class="glass" cx="100" cy="100" r="62"/></svg>'
    )


def quality_band(quality: Optional[float]) -> tuple[str, int]:
    if quality is None:
        return "Quality not scored", 0
    band = "High" if quality >= 0.8 else ("Medium" if quality >= 0.5 else "Low")
    return f"{band} source quality", max(1, min(5, round(quality * 5)))


def evidence_html(claim: ClaimItem) -> str:
    items = claim.get("evidence", [])
    if not items:
        note = ("No source turned up for this one. “Couldn’t verify” means we couldn’t check it, "
                "not that it’s false." if claim["verdict"] == "unverifiable" else "No evidence is attached to this verdict.")
        return f'<p class="none">{esc(note)}</p>'
    rows = []
    for item in items:
        label, filled = quality_band(item.get("quality"))
        meter = "".join(f'<i class="{"on" if i < filled else ""}"></i>' for i in range(5))
        rows.append(
            f'<li><a href="{esc(safe_url(item.get("url", "#")))}" target="_blank" rel="noopener noreferrer">'
            f'{esc(item.get("title", "Source"))}</a><span class="dom">{esc(item.get("domain", ""))}</span>'
            f'<p class="snip">{esc(item.get("snippet", ""))}</p>'
            f'<div class="qrow"><span class="meter" role="img" aria-label="{esc(label)}">{meter}</span>{esc(label)}</div></li>'
        )
    return f'<h4 class="k">Evidence</h4><ul>{"".join(rows)}</ul>'


def claim_html(claim: ClaimItem) -> str:
    meta = vmeta(claim["verdict"])
    chips = [f'<span class="chip">{icon(meta["icon"])}{esc(meta["label"])}</span>']
    if claim.get("weight", 1) > 1:
        chips.append('<span class="chip ghost">Counts double</span>')
    if claim.get("tag"):
        chips.append(f'<span class="chip ghost">Hallucination type: {esc(pretty(claim["tag"]))}</span>')
    why = f'<p class="why">{esc(claim["rationale"])}</p>' if claim.get("rationale") else ""
    return (
        f'<li class="claim {meta["cls"]}"><div class="chips">{"".join(chips)}</div>'
        f'<p class="claimtext">{esc(claim["text"])}</p>{why}<div class="ev">{evidence_html(claim)}</div></li>'
    )


def detail_html(group_id: str, sentence: str, claims: list[ClaimItem]) -> str:
    return (
        f'<section class="detail" id="d-{group_id}" hidden><p class="k">You selected</p>'
        f'<blockquote class="quote">{esc(sentence)}</blockquote>'
        f'<ul class="claims">{"".join(claim_html(c) for c in claims)}</ul></section>'
    )


def sentence_html(group_id: str, sentence: str, claims: list[ClaimItem], index: int) -> str:
    meta = vmeta(worst(claims))
    return (
        f'<span class="sent {meta["cls"]}" role="button" tabindex="0" aria-pressed="false" '
        f'data-g="{group_id}" style="--i:{index}"><span class="mk">{icon(meta["icon"])}</span>'
        f'<span class="sr">{esc(meta["label"])}: </span>{esc(sentence)}</span> '
    )


def metrics_html(metrics: RunMetrics) -> str:
    latency = metrics.get("latency_s", {})
    total = latency.get("total", sum(v for k, v in latency.items() if k != "total"))
    per_agent = "".join(
        f"<li>{esc(name)} <b>{value:.1f}s</b></li>" for name, value in latency.items() if name != "total" and value > 0
    )
    return (
        '<details class="metrics"><summary>Run metrics</summary><dl class="mgrid">'
        f'<div><dt>Latency</dt><dd>{total:.1f}s</dd><ul class="lat">{per_agent}</ul></div>'
        f'<div><dt>Tokens</dt><dd>{metrics.get("tokens", 0):,}</dd></div>'
        f'<div><dt>Estimated cost</dt><dd>${metrics.get("cost_usd", 0.0):.4f}</dd></div></dl></details>'
    )


def report_html(text: str, analysis: Analysis) -> str:
    claims = analysis["claims"]
    paragraphs = split_paragraphs(text)
    flat_sentences = [s for para in paragraphs for s in para]
    by_sentence, unmatched = attach_claims(flat_sentences, claims)

    body: list[str] = []
    details: list[str] = []
    groups: list[tuple[str, list[ClaimItem]]] = []
    cursor = 0
    for para in paragraphs:
        parts = []
        for sentence in para:
            matched = by_sentence.get(cursor)
            if matched:
                group_id = f"g{cursor}"
                parts.append(sentence_html(group_id, sentence, matched, len(groups)))
                details.append(detail_html(group_id, sentence, matched))
                groups.append((group_id, matched))
            else:
                parts.append(f'<span class="plain">{esc(sentence)}</span> ')
            cursor += 1
        body.append(f'<p class="text">{"".join(parts)}</p>')

    also = ""
    if unmatched:
        chips = []
        for n, claim in enumerate(unmatched):
            group_id = f"gu{n}"
            chips.append(sentence_html(group_id, claim["text"], [claim], len(groups)))
            details.append(detail_html(group_id, claim["text"], [claim]))
            groups.append((group_id, [claim]))
        also = f'<div class="also"><p class="k">Also checked</p><p class="text">{"".join(chips)}</p></div>'

    first = ""
    if groups:
        first = max(groups, key=lambda g: vmeta(worst(g[1]))["rank"])[0]

    counts = {v: sum(1 for c in claims if c["verdict"] == v) for v in VERDICT_ORDER}
    tally = "".join(
        f'<span class="chip {vmeta(v)["cls"]}">{icon(vmeta(v)["icon"])}{esc(vmeta(v)["label"])} · {n}</span>'
        for v, n in counts.items() if n
    )
    score = analysis["credibility"]
    coverage_pct = round(analysis["coverage"] * 100)
    confidence = analysis["confidence"] if analysis["confidence"] in ("low", "medium", "high") else "low"
    dots = {"low": "●○○", "medium": "●●○", "high": "●●●"}[confidence]
    demo = '<span class="demo-badge">Demo data — nothing was actually checked</span>' if analysis.get("demo") else ""
    no_claims = "" if groups else '<p class="none">No checkable claims were found in this answer.</p>'

    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<style>{TOKENS_CSS}{REPORT_CSS}</style></head>"
        f'<body data-first="{first}"><main class="report">'
        f'<header class="top">{lens_svg(score)}<div>'
        '<p class="k">Credibility score</p>'
        f'<p class="big"><span data-count="{score}">{score}</span><span class="of">/ 100</span></p>'
        '<dl class="facts">'
        f'<div><dt>Verification coverage</dt><dd><span data-count="{coverage_pct}">{coverage_pct}</span>% of checkable claims</dd></div>'
        f'<div><dt>Confidence</dt><dd>{esc(confidence.capitalize())}<span class="dots" aria-hidden="true">{dots}</span></dd></div></dl>'
        '<p class="note">A weighted tally of the verdicts below. It is not the probability that the answer is true.</p>'
        f'{demo}</div><div class="tally">{tally}</div></header>'
        '<section class="grid"><article class="answer" aria-label="The answer, read closely">'
        '<h2 class="k">The answer, read closely · select a sentence</h2>'
        f'{"".join(body)}{also}{no_claims}</article>'
        '<aside class="panel" id="panel" aria-live="polite" aria-label="Evidence for the selected sentence">'
        f'{"".join(details)}</aside></section>'
        f'{metrics_html(analysis.get("metrics", {}))}</main>'
        f"<script>{REPORT_JS}</script></body></html>"
    )


def report_height(text: str) -> int:
    answer = math.ceil(len(text) / 55) * 36 + 110
    return int(min(1500, 340 + max(560, answer)))


def brand_html() -> str:
    return _flat(
        """
        <div class="brand">
        <svg width="30" height="30" viewBox="0 0 30 30" fill="none" aria-hidden="true">
        <circle cx="15" cy="15" r="13" stroke="#A78BFA" stroke-width="1.6"/>
        <circle cx="15" cy="15" r="7" stroke="#67E8F9" stroke-width="1.4"/>
        <circle cx="15" cy="15" r="1.8" fill="#E8ECF8"/></svg>
        <span>Observatory</span><small>LLM reliability</small></div>
        """
    )


def hero_html() -> str:
    ticks = "".join(
        f'<line x1="200" y1="{8 if i % 6 == 0 else 14}" x2="200" y2="22" transform="rotate({i * 5} 200 200)"/>'
        for i in range(72)
    )
    stars = "".join(
        f'<circle class="hl-star" cx="{x}" cy="{y}" r="{r}" fill="#E8ECF8" style="animation-delay:{d}s"/>'
        for x, y, r, d in [(70, 90, 2.4, 0), (330, 120, 2, 1.2), (310, 300, 2.8, 2.1), (86, 296, 1.8, .6), (200, 40, 2, 3)]
    )
    keys = "".join(
        f'<span class="chip {vmeta(v)["cls"]}">{icon(vmeta(v)["icon"])}{esc(vmeta(v)["label"])}</span>'
        for v in ("supported", "partially_supported", "refuted", "unverifiable")
    )
    return _flat(
        f"""
        <section class="hero"><div>
        <p class="eyebrow">Claim by claim</p>
        <h1>Paste an answer.<br><em>We’ll look closely.</em></h1>
        <p class="lede">Every sentence is split into claims and held up against sources. You get each one marked
        &mdash; confirmed, shaky, contradicted, or out of reach &mdash; and the evidence behind it, not just a number.</p>
        <div class="keyrow">{keys}</div></div>
        <div class="hero-lens"><svg viewBox="0 0 400 400" fill="none" aria-hidden="true"><defs>
        <radialGradient id="hg" cx="50%" cy="44%" r="56%"><stop offset="0" stop-color="#A78BFA" stop-opacity=".55"/>
        <stop offset=".7" stop-color="#1B2450" stop-opacity=".92"/><stop offset="1" stop-color="#070B17"/></radialGradient>
        <linearGradient id="hr" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#A78BFA"/>
        <stop offset="1" stop-color="#67E8F9"/></linearGradient></defs>
        <g class="hl-ring"><circle cx="200" cy="200" r="188" stroke="#2A3562" stroke-width="1.5"/>
        <g stroke="#3A4778" stroke-width="1.4">{ticks}</g></g>
        <circle cx="200" cy="200" r="152" stroke="url(#hr)" stroke-width="2" stroke-dasharray="2 9"/>
        <circle class="hl-glass" cx="200" cy="200" r="118" fill="url(#hg)" stroke="#34406F"/>
        <path d="M200 124v152M124 200h152" stroke="#67E8F9" stroke-opacity=".35" stroke-width="1"/>
        {stars}</svg></div></section>
        """
    )


def thinking_html(n_sentences: int) -> str:
    noun = "sentence" if n_sentences == 1 else "sentences"
    return _flat(
        f"""
        <div class="thinking" role="status" aria-live="polite">
        <svg class="think-lens" viewBox="0 0 96 96" fill="none" aria-hidden="true">
        <circle cx="48" cy="48" r="44" stroke="#2A3562" stroke-width="1.5" stroke-dasharray="2 6"/>
        <circle class="tg" cx="48" cy="48" r="28" fill="#1B2450" stroke="#A78BFA" stroke-width="1.6"/>
        <path d="M48 30v36M30 48h36" stroke="#67E8F9" stroke-opacity=".5"/></svg>
        <div><p class="think-line">Looking closely at {n_sentences} {noun}…</p>
        <ol class="agents">
        <li style="--d:0s"><span class="star" style="--d:0s"></span><b>Understanding</b>splitting the answer into claims</li>
        <li style="--d:1.3s"><span class="star" style="--d:1.3s"></span><b>Critic</b>poking at weak reasoning</li>
        <li style="--d:2.6s"><span class="star" style="--d:2.6s"></span><b>Verification</b>holding claims up to sources</li>
        </ol></div></div>
        """
    )


def said_html(text: str) -> str:
    words = len(text.split())
    preview = re.sub(r"\s+", " ", text).strip()
    preview = esc(preview[:150]) + ("…" if len(preview) > 150 else "")
    return _flat(f'<div class="said"><span class="k">You pasted · {words} words</span><p>{preview}</p></div>')


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def queue_sample() -> None:
    st.session_state["queued"] = SAMPLE_ANSWER


def show_report(text: str, analysis: Analysis) -> None:
    components.html(report_html(text, analysis), height=report_height(text), scrolling=True)


def main() -> None:
    st.set_page_config(page_title="LLM Observatory", layout="wide")
    st.markdown(f"<style>{TOKENS_CSS}{PAGE_CSS}</style>", unsafe_allow_html=True)
    ss = st.session_state
    ss.setdefault("turns", [])

    prompt = st.chat_input("Paste an AI answer and press Enter. We’ll look closely.")
    text = prompt or ss.pop("queued", None)

    st.markdown(brand_html(), unsafe_allow_html=True)
    if not ss["turns"] and not text:
        st.markdown(hero_html(), unsafe_allow_html=True)
        st.button("Try a sample answer", on_click=queue_sample)

    for turn in ss["turns"]:
        st.markdown(said_html(turn["text"]), unsafe_allow_html=True)
        show_report(turn["text"], turn["analysis"])

    if text:
        st.markdown(said_html(text), unsafe_allow_html=True)
        slot = st.empty()
        slot.markdown(thinking_html(count_sentences(text)), unsafe_allow_html=True)
        try:
            analysis = analyse(text)
        except Exception as exc:  # noqa: BLE001 - show a friendly message instead of a stack trace
            slot.empty()
            st.error(f"Couldn’t finish the analysis: {exc}. If you are using the real backend, check that it is running.")
            return
        slot.empty()
        show_report(text, analysis)
        ss["turns"].append({"text": text, "analysis": analysis})


main()
