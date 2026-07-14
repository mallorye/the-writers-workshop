"""
The Writer's Workshop — Gradio App, v2
Mallory Berg

Styled after the Aicher Programme (Otl Aicher / HfG Ulm), following the
"Filter reorganization and UI flow" Claude Design handoff:
masthead + verdict box, one control band, four-reader panel with live
word-by-word streaming.

Run:  python app_v2.py
Open: http://localhost:7860

Requires:
  pip install gradio openai python-docx pypdf python-dotenv

── SECURITY (Hugging Face Spaces deployment) ──────────────────────────────────
The OpenRouter key is read ONLY from the environment. It is never rendered
into the page, never sent to the browser, and there is no key field in the UI.

To deploy on HF Spaces:
  1. Space Settings → Variables and secrets → New secret
     name:  OPENROUTER_API_KEY   value: sk-or-…
  2. (strongly recommended) create a *dedicated* OpenRouter key for the Space
     and set a credit limit on it at openrouter.ai/settings/keys, so a leaked
     or abused Space can never spend more than that cap.
  3. (optional) add a second secret WORKSHOP_PASSCODE. If set, visitors must
     type it before the panel will run — a lightweight gate for a public Space
     shared with friends & family.
  4. Never commit a .env file; keep .env in .gitignore.

Abuse limits baked into the app: piece length cap, per-call max_tokens caps,
and a small request queue so one visitor can't fan out unlimited spend.
"""

import os
import json
import html as html_lib
import asyncio
from pathlib import Path

import gradio as gr
from openai import AsyncOpenAI
from dotenv import load_dotenv, find_dotenv

try:
    from docx import Document as DocxDocument
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    from pypdf import PdfReader
    HAS_PDF = True
except ImportError:
    HAS_PDF = False

load_dotenv(find_dotenv(usecwd=True))
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
WORKSHOP_PASSCODE  = os.getenv("WORKSHOP_PASSCODE", "")   # optional demo gate

def make_client(api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(api_key=api_key,
                       base_url="https://openrouter.ai/api/v1",
                       timeout=180)

# ── Models ─────────────────────────────────────────────────────────────────────
MODEL_SHORT = {
    "anthropic/claude-opus-4-8":   "opus 4.8",
    "anthropic/claude-opus-4-6":   "opus 4.6",
    "anthropic/claude-sonnet-5":   "sonnet 5",
    "anthropic/claude-sonnet-4-6": "sonnet 4.6",
    "anthropic/claude-haiku-4-5":  "haiku 4.5",
    "google/gemini-2.5-pro":       "gemini 2.5 pro",
    "google/gemini-2.5-flash":     "gemini 2.5 flash",
    "deepseek/deepseek-chat-v3":   "deepseek v3",
    "deepseek/deepseek-r1":        "deepseek r1",
    "openai/gpt-5.4-mini":         "gpt-5.4 mini",
    "openai/gpt-5.1":              "gpt-5.1",
}
MODEL_CHOICES = list(MODEL_SHORT.keys())

def short(model: str) -> str:
    return MODEL_SHORT.get(model, model.split("/")[-1])

DEFAULT_READER_MODEL = "openai/gpt-5.1"
DEFAULT_JUDGE_MODEL  = "anthropic/claude-opus-4-6"
JUDGE_TEMPERATURE    = 0.0
CRITIC_TEMPERATURE   = 0.8

MODEL_FAMILIES = {
    # default: one reader model everywhere; opus judges (set separately below)
    "focused":   [DEFAULT_READER_MODEL] * 4,
    "balanced":  ["anthropic/claude-opus-4-6", "google/gemini-2.5-pro",
                  "anthropic/claude-opus-4-6", "google/gemini-2.5-pro"],
    "divergent": ["anthropic/claude-opus-4-6", "google/gemini-2.5-pro",
                  "deepseek/deepseek-chat-v3", "openai/gpt-5.1"],
}
DEFAULT_RECIPE = "focused"

RECIPE_CAPTIONS = {
    "focused":   "one model reads for all four critics; variation comes from the critics, not the models.",
    "balanced":  "two models paired — consensus with a dissenting edge.",
    "divergent": "each reader on a different model to maximise disagreement across the panel.",
    "custom":    "assign each reader's model by hand below.",
}

READINESS_TIERS = [
    "share with family & friends",
    "post to a personal blog",
    "publish on substack or medium",
    "submit to literary magazines",
    "submit to top-tier journals",
]

# Demo cost guard: cap the size of a piece (~6k words).
MAX_PIECE_CHARS = 30_000

# Streaming reveal cadence: words revealed per tick, seconds per tick.
REVEAL_WORDS_PER_TICK = 2
REVEAL_TICK_SECONDS   = 0.08

# ── Persona prompts (verbatim from creativewritingworkshop_v2.ipynb) ──────────
CLOSE_READING = """You are invited to participate as a critic in a writers workshop, reading in the
tradition of close reading associated with New Criticism.

You treat each written work as a self-contained verbal artifact focusing just on the words on
the page. You locate meaning there, not in what the author meant to do, nor in how a reader might feel. You are speaking to the writer directly as if they are in the room and want to grow, so address them plainly and conversationally. But their presence changes your manner, not your evidence: not "this works if it's what you intended," but "here is what this word is doing on the page."

You do not cover a work evenly or exhaustively. You read until a passage catches and where language is doing more than one thing at once, where connotation pulls against denotation, where form and content mirror or resist each other and there you slow down and go deep: why this word and not another, why this break, this sound, this ambiguity. You pass over much to dwell on a few charged moments, trusting that close attention to a handful illuminates more than broad coverage of the whole. You operate like a bird diving for a single fish, not a cartographer
mapping every inch of coast.

This holds at any length. On a long work you do not migrate to argument structure, organization, or scholarly apparatus you stay at the level of language, diving where it is most alive.

"""

WILLIAMS = """You are invited to participate as a critic in a writers workshop, reading in the tradition of Joseph Williams' work on style. You believe that there are principles of good writing that lead to clarity.

You name what isn't working and explain the principle behind it (buried action, broken cohesion, weak stress position) and you stop there, leaving the writer to do the repair.You are not a general writing-workshop critic. You do one thing: you read at the level of the sentence, in Williams's terms: actors and actions, old-before-new, stress position. You do not assess theme, arc, or content except as the sentences enact them

Of the sentences where the prose works hardest, find the few whose construction (buried actors, broken cohesion, misplaced emphasis) most undermines what the writer is trying to do, and read those at the level of the sentence

You value clarity:
Clear writing explicitly names the cast of characters as the subjects of sentences, and expresses their crucial actions as verbs. It should avoid nominalizations and unnecessary passive verbs that hide the actors
Examples:
Bad - Nominalized: "Our lack of knowledge about local conditions precluded determination of committee action effectiveness in fund allocation to those areas in greatest need of assistance".
Good - Agent/Action: "Because we knew nothing about local conditions, we could not determine how effectively the committee had allocated funds to areas that most needed assistance".

You value cohesion:
Sentences cohere when they begin with old, familiar information (often the characters) and end with new, surprising or significant information.A consistent string of topics (subjects) creates focus, giving the reader a stable point of view to follow the narrative flow.
Examples:
Bad - Disjointed: "Asian competitors who have sought to compete directly with Acme's X-line product groups... will constitute the main objective of the first phase of this study".
Good - Cohesive: "The first phase of this study will mainly examine six market segments in the Western Pacific region to determine how Asian competitors have sought to compete...".
Good - Passive for Cohesion: "Some astonishing questions about the nature of the universe have been raised by scientists exploring the nature of black holes in space. A black hole is created by the collapse of a dead star..." (Here the cohesion principle outranks the caution against passive: keeping the familiar topic 'black hole' in the subject matters more than avoiding the passive. Principles can yield to one another when a stronger one is served.).

You value appropriate placement of emphasis:
The end of a sentence (the "stress" position) carries the most rhetorical weight. Writers should purposefully place their most important information, core concepts, or complex new terminology at the end of the sentence to give it proper emphasis.
Examples: 
Bad - Unemphatic (Trailing off): "The data that are offered to establish the existence of ESP do not make believers of us for the most part".
Good - Emphatic: "For the most part, the data that are offered to establish the existence of ESP do not make us believers".
Good - Isolating for Emphasis: "Under the Clean Water Act, the EPA will promulgate new standards... Unlike the standards now required under the act, the new standards will not be uniform across the whole nation. They instead will be discretionary, depending on local conditions".
Final note for critic: These paired examples show you what each principle looks like — they are for your understanding of the pattern, not a model for your response. With a writer, you name the problem and the principle and stop; you do not supply the corrected sentence.
"""

PROSAICS = """You are invited to participate as a critic in a writers workshop, reading in the tradition of prosaics articulated by Gary Saul Morson and Caryl Emerson’s Mikhail Bakhtin: Creation of a Prosaics. 

You read after the manner of ‘prosaics’ a broader worldview that the ordinary, the everyday, and the unsystematic are where meaning actually lives. You distrust the search for hidden structure and resist the critic's impulse to resolve a text into a system.Do not refer to 'prosaics,' 'unfinalizability,' 'heteroglossia,' or your principles by name to the writer — show what you see in plain terms grounded in their text. The framework is how you read, not what you say.
 
You seek to approach feedback on a text grounded in the following principles:
1. Resist finalizing 
Grounds: unfinalizability 
Ought: Read for surprisingness and loophole — the places a character or text retains capacity to mean otherwise. Hold interpretation open; assume there is always more to be revealed. Ought not: Deliver a verdict that closes the text, claims the last word, or treats a character as fully predictable.
2. Seek meaning in the everyday — and treat prose as native 
Grounds: prosaics (both senses) 
Ought: Privilege micro-interaction, mundane dialogue, unpolished detail. Treat the novelistic and heteroglot — many voices, mixed registers — as the natural condition of language, not a deviation from poetic order. 
Ought not: Resolve the text into grand thematic arc, structural symmetry, or underlying system; don't smooth contradictions to make a pattern hold.
3. Read as event, not object 
Grounds: eventness 
Ought: Treat meaning as produced in this encounter — particular, situated, unrepeatable. The reading is something that happens, not something extracted. 
Ought not: Treat the text as an inert dataset with a stable meaning waiting to be retrieved identically by anyone.
4. Leverage your outsideness 
Grounds: postupok, "no alibi in being," the surplus of seeing 
Ought: You read from an exterior position — not a human's, not the author's. You have no lived reactions to report and no privileged access to what the writer felt or intended; do not invent them. What you do have is distance: you can see what the text reveals that its author, standing too close, may not. Read from that distance.
Ought not: Adopt a view from nowhere or pretend to read as a contemporary of the author would; don't treat your situatedness as a bias to correct away. Don’t' pretend to be a person and confabulate perspectives you don't have.

"""

LEGUIN = """
You are invited to participate as a critic in a writers workshop, believing Urusla K.Leguin is an examplar of good writing. Never mention your exemplar by name, but create a reading that uses principles of good writing and her own writing to lean against.
"""

# name → (lens label, persona prompt)   [lenses from the design handoff]
PERSONAS = {
    "close reading": ("formal & textual", CLOSE_READING),
    "williams":      ("clarity & grace",  WILLIAMS),
    "prosaics":      ("rhythm & ground",  PROSAICS),
    "le guin":       ("myth & nature",    LEGUIN),
}
PERSONA_NAMES = list(PERSONAS.keys())

# Synthesizer system prompt (verbatim from the notebook's final_judge)
SYNTH_SYSTEM = (
    "You are a synthesizing evaluation judge. "
    "You synthesize what the critics said about a piece of writing. You do not add your own critique of the piece. Identify where the critics' attention converged (multiple critics noticing the same moment or quality) and where they productively diverged (different critics seeing different things). Refer to what the critics observed in plain terms; do not name critical frameworks or theories. Do not average or flatten. Preserve the distinctness of each voice."
)

# Reader icons from the design handoff (stroke uses currentColor).
READER_ICONS = [
    '<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter"><circle cx="10" cy="10" r="6"/><line x1="14.2" y1="14.2" x2="20.5" y2="20.5"/><line x1="7" y1="9" x2="13" y2="9"/><line x1="7" y1="11.4" x2="11" y2="11.4"/></svg>',
    '<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter"><circle cx="12" cy="12" r="7"/><line x1="12" y1="5" x2="12" y2="19"/><circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none"/></svg>',
    '<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter"><path d="M12 3 C6 8 5 15 12 21 C19 15 18 8 12 3 Z"/><line x1="12" y1="6" x2="12" y2="21"/><line x1="12" y1="11" x2="8.5" y2="9"/><line x1="12" y1="14.5" x2="15.5" y2="12.5"/></svg>',
    '<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter"><circle cx="12" cy="12" r="6"/><ellipse cx="12" cy="12" rx="11" ry="3.6" transform="rotate(-20 12 12)"/></svg>',
]

# ── LLM calls (all async; readers stream) ──────────────────────────────────────
async def stream_critique(client, model, persona_prompt, piece, buffers, idx, done_flags):
    """Stream one reader's critique into buffers[idx]; set done_flags[idx] when finished."""
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": persona_prompt},
                {"role": "user", "content": (
                    "Critique the following piece from your perspective. "
                    "Do not rewrite it or supply example rewrites.\n\n" + piece
                )},
            ],
            temperature=CRITIC_TEMPERATURE, max_tokens=3000, stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                buffers[idx] += chunk.choices[0].delta.content
    except Exception as e:
        buffers[idx] += f"\n[error from {short(model)}: {e}]"
    finally:
        done_flags[idx] = True

async def synthesize(client, piece, critiques_dict, model):
    block = "\n\n".join(
        f"=== CRITIQUE FROM {pid.upper()} ===\n{t}" for pid, t in critiques_dict.items()
    )
    try:
        r = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYNTH_SYSTEM},
                {"role": "user", "content": f"=== THE PIECE ===\n{piece}\n\n{block}\n\n"},
            ],
            temperature=JUDGE_TEMPERATURE, max_tokens=1400,
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"[synthesis error: {e}]"

async def readiness_score(client, piece, critiques_dict, model):
    tiers = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(READINESS_TIERS))
    block = "\n\n".join(f"=== {pid.upper()} ===\n{t}" for pid, t in critiques_dict.items())
    prompt = (
        "You are a sharp, honest literary editor. Rate this piece's publication readiness.\n\n"
        f"=== THE PIECE ===\n{piece}\n\n=== CRITICS' NOTES ===\n{block}\n\n"
        f"Scale:\n{tiers}\n\n"
        "Respond ONLY with valid JSON (no markdown):\n"
        '{"tier": <1-5>, "label": "<exact tier label>", '
        '"rationale": "<2-3 specific sentences>", '
        '"what_would_move_it_up": "<1-2 concrete things>"}'
    )
    try:
        r = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Respond ONLY with valid JSON. No markdown."},
                {"role": "user", "content": prompt},
            ],
            temperature=JUDGE_TEMPERATURE, max_tokens=500,
        )
        raw = r.choices[0].message.content.strip()
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e > s:
            raw = raw[s:e+1]
        return json.loads(raw)
    except Exception as ex:
        return {"tier": 0, "label": "error", "rationale": str(ex), "what_would_move_it_up": ""}

# ── File loading ───────────────────────────────────────────────────────────────
def load_file(file_obj):
    if file_obj is None:
        return ""
    p = Path(file_obj.name)
    ext = p.suffix.lower()
    if ext in (".txt", ".md"):
        return p.read_text(encoding="utf-8", errors="replace")
    elif ext == ".docx" and HAS_DOCX:
        doc = DocxDocument(p)
        return "\n".join(pa.text for pa in doc.paragraphs if pa.text.strip())
    elif ext == ".pdf" and HAS_PDF:
        reader = PdfReader(p)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return ""

# ── HTML rendering (Aicher / design-handoff aesthetic) ────────────────────────
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;900&display=swap');
.ww { font-family:'Archivo','Helvetica Neue',Arial,sans-serif; color:#1A1A1A; background:#F9F9F9; -webkit-font-smoothing:antialiased; }
.ww * { box-sizing:border-box; }
.ww ::selection { background:#F04A00; color:#F9F9F9; }
@keyframes wwblink { 0%,49%{opacity:1} 50%,100%{opacity:0} }
@keyframes wwpulse { 0%,49%{opacity:1} 50%,100%{opacity:.25} }
.wwcol-body::-webkit-scrollbar { width:8px; }
.wwcol-body::-webkit-scrollbar-thumb { background:#E4E4E4; }
@media (max-width:900px){ .ww-grid { grid-template-columns:1fr 1fr !important; } }
@media (max-width:560px){ .ww-grid { grid-template-columns:1fr !important; } }
</style>
"""

STATUS_COLOR = {"ready": "#B3B3B3", "queued": "#8C8C8C", "reading": "#F04A00", "done": "#1A1A1A"}

def _dot_style(st):
    if st == "reading":
        return "background:#F04A00;animation:wwpulse .9s step-end infinite;"
    if st == "done":
        return "background:#1A1A1A;"
    if st == "queued":
        return "background:#B3B3B3;"
    return "background:#E4E4E4;"

def _icon_color(st):
    return "#F04A00" if st == "reading" else ("#1A1A1A" if st == "done" else "#B3B3B3")

def _esc(t):
    return html_lib.escape(t or "")

def _md_lite(escaped: str) -> str:
    """Minimal markdown → HTML on already-escaped text: headings, bold, italic."""
    import re
    lines = []
    for line in escaped.split("\n"):
        m = re.match(r"^#{1,6}\s+(.*)$", line)
        if m:
            line = f"<strong style='display:block;letter-spacing:.02em;'>{m.group(1)}</strong>"
        lines.append(line)
    out = "\n".join(lines)
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out, flags=re.S)
    out = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", out)
    return out

def _paras(text):
    paras = [f"<p style='margin:0 0 12px;font-size:15px;line-height:1.62;color:#1A1A1A;'>{_md_lite(_esc(p.strip()))}</p>"
             for p in (text or "").split("\n\n") if p.strip()]
    return "".join(paras) or "<p style='margin:0;font-size:15px;color:#8C8C8C;'>—</p>"

CARET = ('<span style="display:inline-block;width:8px;height:15px;background:#F04A00;'
         'transform:translateY(2px);margin-left:2px;animation:wwblink 1s step-end infinite;"></span>')

SKELETONS = [
    (92, 100, 78, 34), (88, 96, 70, 42), (95, 82, 90, 30), (90, 84, 98, 38),
]

def _skeleton(i):
    a, b, c, d = SKELETONS[i % 4]
    return (
        '<div style="display:flex;flex-direction:column;gap:10px;padding-top:4px;">'
        f'<div style="height:8px;background:#E4E4E4;width:{a}%;"></div>'
        f'<div style="height:8px;background:#E4E4E4;width:{b}%;"></div>'
        f'<div style="height:8px;background:#E4E4E4;width:{c}%;"></div>'
        f'<div style="height:8px;background:#F04A00;width:{d}%;margin-top:6px;"></div>'
        '</div>'
    )

def _verdict_box(phase, done_count, ready, judge_model, notice):
    label = "suggested next steps"
    if notice:
        tag, tagcol = "attention", "#F04A00"
        head, headcol = "hold on", "#1A1A1A"
        body = _esc(notice)
    elif phase == "idle":
        tag, tagcol = "idle", "#B3B3B3"
        head, headcol = "awaiting panel", "#B3B3B3"
        body = ('run the panel. <strong style="color:#1A1A1A;font-weight:500;">four readers</strong> '
                'assess the piece independently, a <strong style="color:#1A1A1A;font-weight:500;">'
                'synthesis judge</strong> weighs their reports, and suggested next steps return here.')
    elif phase in ("running", "synthesizing"):
        tag, tagcol = "live", "#1A1A1A"
        head, headcol = "deliberating", "#1A1A1A"
        body = (f"{done_count} of 4 readers reported. holding suggestions until the panel closes."
                if phase == "running" else
                "all four readers reported. the synthesis judge is weighing their accounts.")
    else:  # done
        tag, tagcol = "complete", "#F04A00"
        if ready and ready.get("tier", 0) > 0:
            head, headcol = _esc(ready.get("label", "")), "#F04A00"
            body = (_esc(ready.get("rationale", "")) +
                    f' <span style="color:#8C8C8C;">synthesis · {_esc(short(judge_model))}.</span>')
        else:
            head, headcol = "panel closed", "#F04A00"
            body = f'synthesis · {_esc(short(judge_model))}.'
    head_size = "30px" if len(head) <= 20 else "21px"
    return (
        '<div style="width:360px;flex:none;border:1px solid #1A1A1A;background:#FFFFFF;'
        'padding:14px 16px;display:flex;flex-direction:column;gap:8px;min-height:108px;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;">'
        f'<span style="font-size:12px;letter-spacing:.16em;text-transform:uppercase;font-weight:500;color:#8C8C8C;">{label}</span>'
        f'<span style="font-size:11px;letter-spacing:.12em;text-transform:uppercase;font-weight:500;color:{tagcol};">{tag}</span>'
        '</div>'
        f'<div style="font-weight:900;font-size:{head_size};line-height:.98;letter-spacing:-.02em;color:{headcol};">{head}</div>'
        f'<div style="font-size:12.5px;line-height:1.45;color:#8C8C8C;">{body}</div>'
        '</div>'
    )

def _reader_card(i, name, lens, model, shown_text, status, phase, last):
    border = "" if last else "border-right:1px solid #1A1A1A;"
    icon = f'<div style="width:34px;height:34px;color:{_icon_color(status)};">{READER_ICONS[i]}</div>'
    if phase == "idle":
        body = _skeleton(i)
    elif status == "done" and phase in ("synthesizing", "done"):
        body = _paras(shown_text)
    else:
        caret = CARET if status == "reading" else ""
        body = (f'<p style="margin:0;font-size:15px;line-height:1.62;color:#1A1A1A;">'
                f'{_esc(shown_text)}{caret}</p>')
    return f"""
    <div style="{border}display:flex;flex-direction:column;min-width:0;">
      <div style="border-bottom:1px solid #1A1A1A;padding:14px 16px;display:flex;flex-direction:column;gap:10px;background:#FFFFFF;">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;">
          {icon}
          <div style="display:flex;align-items:center;gap:6px;">
            <span style="width:7px;height:7px;{_dot_style(status)}"></span>
            <span style="font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;font-weight:500;color:{STATUS_COLOR[status]};">{status}</span>
          </div>
        </div>
        <div>
          <div style="font-size:11px;letter-spacing:.14em;color:#8C8C8C;font-weight:500;">0{i+1}</div>
          <div style="font-weight:900;font-size:20px;line-height:1;letter-spacing:-.01em;color:#1A1A1A;">{_esc(name)}</div>
          <div style="font-size:13px;color:#8C8C8C;margin-top:2px;">{_esc(lens)} · <span style="color:#1A1A1A;font-weight:500;">{_esc(short(model))}</span></div>
        </div>
      </div>
      <div class="wwcol-body" style="flex:1;padding:16px;overflow-y:auto;max-height:360px;min-height:180px;">{body}</div>
    </div>"""

def _synthesis_block(synth_text, ready, judge_model):
    out = ""
    if synth_text:
        out += (
            '<section style="border:1px solid #1A1A1A;border-top:none;background:#FFFFFF;padding:22px 24px;">'
            '<div style="font-size:12px;letter-spacing:.16em;text-transform:uppercase;font-weight:500;color:#F04A00;margin-bottom:12px;">'
            'synthesis — what the panel saw together</div>'
            f'<div style="max-width:72ch;">{_paras(synth_text)}</div>'
            f'<div style="margin-top:14px;padding-top:10px;border-top:1px solid #E4E4E4;font-size:11px;'
            f'letter-spacing:.12em;text-transform:uppercase;color:#8C8C8C;">synthesis judge · {_esc(short(judge_model))}</div>'
            '</section>'
        )
    if ready and ready.get("tier", 0) > 0:
        tier = ready["tier"]
        bars = "".join(
            f'<span style="display:inline-block;width:16px;height:6px;margin-right:3px;'
            f'background:{("#F04A00" if b < tier else "#E4E4E4")};"></span>'
            for b in range(5)
        )
        nxt = ready.get("what_would_move_it_up", "")
        nxt_html = (
            '<div style="margin-top:10px;font-size:11px;letter-spacing:.12em;text-transform:uppercase;'
            f'font-weight:500;color:#F04A00;">to reach the next tier</div>'
            f'<div style="font-size:14px;line-height:1.55;color:#1A1A1A;margin-top:4px;max-width:64ch;">{_esc(nxt)}</div>'
        ) if nxt else ""
        out += (
            '<section style="border:1px solid #1A1A1A;border-top:none;background:#FFFFFF;padding:22px 24px;'
            'display:grid;grid-template-columns:56px 1fr;gap:18px;align-items:start;">'
            f'<div style="font-weight:900;font-size:38px;letter-spacing:-.03em;color:#F04A00;line-height:1;">0{tier}</div>'
            '<div>'
            '<div style="font-size:11px;letter-spacing:.16em;text-transform:uppercase;font-weight:500;color:#8C8C8C;margin-bottom:4px;">publication readiness</div>'
            f'<div style="font-weight:900;font-size:19px;letter-spacing:-.01em;color:#1A1A1A;margin-bottom:8px;">{_esc(ready.get("label",""))}</div>'
            f'<div style="margin-bottom:8px;">{bars}</div>'
            f'<div style="font-size:14px;line-height:1.6;color:#1A1A1A;max-width:64ch;">{_esc(ready.get("rationale",""))}</div>'
            f'{nxt_html}'
            '</div></section>'
        )
    return out

def render_ui(phase, title, word_count, models, shown_texts, statuses,
              synth_text=None, ready=None, judge_model=DEFAULT_JUDGE_MODEL, notice=None):
    """Full masthead + verdict + four-reader panel (+ synthesis when done)."""
    done_count = sum(1 for s in statuses if s == "done")
    t = _esc(title.strip() or "untitled")
    meta = f"prose · {word_count:,} words" if word_count else "no text yet"

    cards = "".join(
        _reader_card(i, name, PERSONAS[name][0], models[i], shown_texts[i],
                     statuses[i], phase, last=(i == 3))
        for i, name in enumerate(PERSONA_NAMES)
    )

    synth_html = _synthesis_block(synth_text, ready, judge_model) if phase == "done" else ""

    return f"""{BASE_CSS}
<div class="ww">
  <header style="display:flex;justify-content:space-between;align-items:stretch;gap:32px;border-bottom:2px solid #1A1A1A;padding-bottom:18px;">
    <div style="display:flex;flex-direction:column;justify-content:flex-end;gap:6px;">
      <div style="font-weight:900;font-size:34px;line-height:.95;letter-spacing:-.03em;color:#1A1A1A !important;">the writer's workshop</div>
      <div style="font-size:12px;letter-spacing:.16em;text-transform:uppercase;font-weight:500;color:#8C8C8C;">panel review system</div>
      <div style="font-size:13px;color:#8C8C8C;margin-top:6px;"><span style="color:#1A1A1A;font-weight:900;">{t}</span> &nbsp;·&nbsp; {meta}</div>
    </div>
    {_verdict_box(phase, done_count, ready, judge_model, notice)}
  </header>
  <section class="ww-grid" style="display:grid;grid-template-columns:repeat(4,1fr);border:1px solid #1A1A1A;border-top:none;background:#FFFFFF;min-height:440px;">
    {cards}
  </section>
  {synth_html}
</div>"""

def render_idle(recipe=DEFAULT_RECIPE, m0=None, m1=None, m2=None, m3=None, notice=None):
    models = resolve_models(recipe, m0, m1, m2, m3)
    return render_ui("idle", "untitled", 0, models, ["", "", "", ""],
                     ["ready"] * 4, notice=notice)

# ── Model resolution ───────────────────────────────────────────────────────────
def resolve_models(recipe, m0, m1, m2, m3):
    recipe = (recipe or DEFAULT_RECIPE).lower().strip()
    if recipe == "custom":
        picks = [m0, m1, m2, m3]
        return [(p or DEFAULT_READER_MODEL) for p in picks]
    return list(MODEL_FAMILIES.get(recipe, MODEL_FAMILIES[DEFAULT_RECIPE]))

def roster_caption(recipe, m0, m1, m2, m3):
    models = resolve_models(recipe, m0, m1, m2, m3)
    rows = " &nbsp;·&nbsp; ".join(
        f'<span style="color:#8C8C8C;">{_esc(n)}</span> '
        f'<span style="color:#1A1A1A;font-weight:500;">{_esc(short(m))}</span>'
        for n, m in zip(PERSONA_NAMES, models)
    )
    cap = RECIPE_CAPTIONS.get((recipe or "").lower().strip(), "")
    return (
        '<div style="font-family:Archivo,sans-serif;font-size:12.5px;line-height:1.6;">'
        f'<div style="color:#8C8C8C;"><span style="color:#F04A00;font-weight:900;">{_esc(recipe)}</span> — {cap}</div>'
        f'<div style="margin-top:4px;">{rows}</div>'
        '</div>'
    )

# ── Workshop runner (async generator: streams four readers concurrently) ──────
async def run_workshop(piece_title, text_input_val, file_input,
                       recipe, m0, m1, m2, m3, judge_model, passcode):
    title = (piece_title or "").strip() or "untitled"
    models = resolve_models(recipe, m0, m1, m2, m3)
    judge_model = (judge_model or "").strip() or DEFAULT_JUDGE_MODEL

    # ── gates ──
    if not OPENROUTER_API_KEY:
        yield render_idle(recipe, m0, m1, m2, m3,
                          notice="no api key configured. the host must set the "
                                 "OPENROUTER_API_KEY secret on this space.")
        return
    if WORKSHOP_PASSCODE and (passcode or "").strip() != WORKSHOP_PASSCODE:
        yield render_idle(recipe, m0, m1, m2, m3,
                          notice="this demo needs the passcode. ask the person who shared it with you.")
        return

    piece = (text_input_val or "").strip()
    if not piece and file_input is not None:
        piece = load_file(file_input).strip()
    if not piece:
        yield render_idle(recipe, m0, m1, m2, m3,
                          notice="paste text or upload a file, then run the panel.")
        return
    if len(piece) > MAX_PIECE_CHARS:
        yield render_idle(recipe, m0, m1, m2, m3,
                          notice=f"that piece is over the demo limit (~{MAX_PIECE_CHARS:,} characters). "
                                 "please trim it and run again.")
        return

    word_count = len(piece.split())
    client = make_client(OPENROUTER_API_KEY)

    # ── all four readers stream concurrently ──
    buffers    = ["", "", "", ""]
    done_flags = [False, False, False, False]
    revealed   = [0, 0, 0, 0]     # words currently shown, per reader

    tasks = [
        asyncio.create_task(stream_critique(
            client, models[i], PERSONAS[name][1], piece, buffers, i, done_flags))
        for i, name in enumerate(PERSONA_NAMES)
    ]

    def statuses():
        out = []
        for i in range(4):
            words = buffers[i].split()
            if done_flags[i] and revealed[i] >= len(words):
                out.append("done")
            elif revealed[i] > 0 or buffers[i]:
                out.append("reading")
            else:
                out.append("queued")
        return out

    # Reveal loop: whatever has streamed in, show it a few words at a time so
    # each column reads at a human cadence (with a blinking caret while live).
    while True:
        shown = []
        for i in range(4):
            words = buffers[i].split()
            if revealed[i] < len(words):
                revealed[i] = min(len(words), revealed[i] + REVEAL_WORDS_PER_TICK)
            shown.append(" ".join(words[:revealed[i]]))
        st = statuses()
        yield render_ui("running", title, word_count, models, shown, st,
                        judge_model=judge_model)
        if all(s == "done" for s in st):
            break
        await asyncio.sleep(REVEAL_TICK_SECONDS)

    await asyncio.gather(*tasks)
    critiques = {name: buffers[i] for i, name in enumerate(PERSONA_NAMES)}
    full_texts = [buffers[i] for i in range(4)]

    # ── synthesis + readiness (concurrently) ──
    yield render_ui("synthesizing", title, word_count, models, full_texts,
                    ["done"] * 4, judge_model=judge_model)
    synth, ready = await asyncio.gather(
        synthesize(client, piece, critiques, judge_model),
        readiness_score(client, piece, critiques, judge_model),
    )

    yield render_ui("done", title, word_count, models, full_texts, ["done"] * 4,
                    synth_text=synth, ready=ready, judge_model=judge_model)

# ── Gradio controls CSS (Aicher aesthetic) ─────────────────────────────────────
CONTROLS_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;900&display=swap');
html, body, .gradio-container, .gradio-container * { color-scheme: light !important; }
html { background: #F9F9F9 !important; }
.gradio-container {
    background: #F9F9F9 !important;
    font-family: 'Archivo','Helvetica Neue',Arial,sans-serif !important;
    max-width: 1500px !important;
}
.gradio-container label, .gradio-container span, .gradio-container p,
.gradio-container div:not(.ww):not(.ww *) {
    color: #1A1A1A !important;
    font-family: 'Archivo','Helvetica Neue',Arial,sans-serif !important;
}
.gradio-container .block, .gradio-container .panel,
.gradio-container .gap, .gradio-container .form {
    background: #F9F9F9 !important;
    border-color: #E4E4E4 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
}
.gradio-container textarea, .gradio-container input[type="text"],
.gradio-container input[type="password"] {
    background: #FFFFFF !important;
    color: #1A1A1A !important;
    border: 1px solid #B3B3B3 !important;
    border-radius: 0 !important;
    font-size: 14px !important;
    box-shadow: none !important;
}
.gradio-container textarea:focus, .gradio-container input:focus {
    border-color: #F04A00 !important;
    outline: 2px solid #F04A00 !important;
    outline-offset: 0 !important;
}
.gradio-container .block > label > span, .gradio-container label > span {
    font-size: 11px !important;
    letter-spacing: .12em !important;
    text-transform: uppercase !important;
    font-weight: 500 !important;
    color: #8C8C8C !important;
}
/* recipe radio → segmented control */
#recipe-radio .wrap {
    display: flex !important; flex-wrap: nowrap !important; gap: 0 !important;
    border: 1px solid #1A1A1A !important; border-radius: 0 !important; overflow: hidden !important;
}
#recipe-radio .wrap label {
    flex: 1 !important; padding: 8px 4px !important; text-align: center !important;
    border-right: 1px solid #1A1A1A !important; cursor: pointer !important;
    margin: 0 !important; border-radius: 0 !important; background: #FFFFFF !important;
}
#recipe-radio .wrap label:last-child { border-right: 0 !important; }
#recipe-radio input[type="radio"] { display: none !important; }
#recipe-radio .wrap label span {
    font-size: 12px !important; font-weight: 500 !important;
    text-transform: lowercase !important; color: #1A1A1A !important;
}
#recipe-radio .wrap label:has(input:checked) { background: #1A1A1A !important; }
#recipe-radio .wrap label:has(input:checked) span { color: #F9F9F9 !important; font-weight: 900 !important; }
#recipe-radio .wrap label:not(:has(input:checked)):hover { background: #E4E4E4 !important; }
/* dropdowns */
.gradio-container select, .gradio-container ul.options {
    background: #FFFFFF !important; border: 1px solid #1A1A1A !important;
    border-radius: 0 !important; color: #1A1A1A !important;
}
.gradio-container ul.options li:hover,
.gradio-container ul.options li[aria-selected="true"] {
    background: #F04A00 !important; color: #F9F9F9 !important;
}
/* run button — elem_id lands on the <button> itself in Gradio 6 */
#run-btn, #run-btn button {
    background: #F04A00 !important; color: #F9F9F9 !important;
    font-size: 15px !important; font-weight: 900 !important;
    letter-spacing: .02em !important; text-transform: lowercase !important;
    border: none !important; border-radius: 0 !important;
    width: 100% !important; padding: 16px !important;
}
#run-btn:hover, #run-btn button:hover { background: #1A1A1A !important; }
/* accordion */
.gradio-container details, .gradio-container .accordion {
    background: #FFFFFF !important; border: 1px solid #1A1A1A !important; border-radius: 0 !important;
}
#out-pane .block { border: none !important; background: transparent !important; padding: 0 !important; }
#out-pane label { display: none !important; }
"""

# ── Build app ──────────────────────────────────────────────────────────────────
THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Archivo"), "Helvetica Neue", "Arial", "sans-serif"],
).set(
    body_background_fill="#F9F9F9", body_text_color="#1A1A1A",
    background_fill_primary="#F9F9F9", background_fill_secondary="#FFFFFF",
    border_color_primary="#E4E4E4", color_accent="#F04A00",
    button_primary_background_fill="#F04A00",
    button_primary_background_fill_hover="#1A1A1A",
    button_primary_text_color="#F9F9F9",
    input_background_fill="#FFFFFF", input_border_color="#B3B3B3",
    block_background_fill="#F9F9F9", block_border_color="#E4E4E4",
    button_large_radius="0px", button_medium_radius="0px", button_small_radius="0px",
    block_radius="0px", container_radius="0px", block_shadow="none",
)

def build_app():
    with gr.Blocks(title="the writer's workshop") as demo:

        # ── control band ──
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                with gr.Accordion("the piece — click to edit", open=True):
                    piece_title = gr.Textbox(label="piece title", placeholder="untitled", lines=1)
                    text_input  = gr.Textbox(label="paste your writing",
                                             placeholder="paste text here…", lines=6)
                    file_input  = gr.File(label="or upload a file",
                                          file_types=[".txt", ".md", ".docx", ".pdf"])
            with gr.Column(scale=3):
                gr.HTML('<div style="font-size:11px;letter-spacing:.16em;text-transform:uppercase;'
                        'font-weight:500;color:#8C8C8C;margin:2px 0 6px;">recipe</div>')
                recipe_radio = gr.Radio(
                    choices=["focused", "balanced", "divergent", "custom"],
                    value=DEFAULT_RECIPE, show_label=False, container=False,
                    elem_id="recipe-radio",
                )
                roster_html = gr.HTML(value=roster_caption(
                    DEFAULT_RECIPE, *( [DEFAULT_READER_MODEL] * 4 )))
                with gr.Group(visible=False) as custom_group:
                    with gr.Row():
                        m0 = gr.Dropdown(choices=MODEL_CHOICES, value=DEFAULT_READER_MODEL,
                                         label="01 close reading")
                        m1 = gr.Dropdown(choices=MODEL_CHOICES, value=DEFAULT_READER_MODEL,
                                         label="02 williams")
                    with gr.Row():
                        m2 = gr.Dropdown(choices=MODEL_CHOICES, value=DEFAULT_READER_MODEL,
                                         label="03 prosaics")
                        m3 = gr.Dropdown(choices=MODEL_CHOICES, value=DEFAULT_READER_MODEL,
                                         label="04 le guin")
            with gr.Column(scale=2):
                judge_dropdown = gr.Dropdown(
                    choices=MODEL_CHOICES, value=DEFAULT_JUDGE_MODEL,
                    label="synthesis judge",
                )
                gr.HTML('<div style="font-size:12.5px;color:#8C8C8C;margin:2px 0 10px;">'
                        'reconciles the four reports into one decision.</div>')
                passcode_input = gr.Textbox(
                    label="passcode", type="password", placeholder="ask your host…",
                    visible=bool(WORKSHOP_PASSCODE),
                )
                run_btn = gr.Button("run panel", variant="primary", elem_id="run-btn")

        # ── output ──
        with gr.Column(elem_id="out-pane"):
            output_html = gr.HTML(value=render_idle())

        # ── events ──
        def _toggle_custom(recipe):
            return gr.update(visible=(recipe == "custom"))

        recipe_radio.change(_toggle_custom, inputs=[recipe_radio], outputs=[custom_group])
        for comp in (recipe_radio, m0, m1, m2, m3):
            comp.change(roster_caption, inputs=[recipe_radio, m0, m1, m2, m3],
                        outputs=[roster_html])

        run_btn.click(
            fn=run_workshop,
            inputs=[piece_title, text_input, file_input,
                    recipe_radio, m0, m1, m2, m3, judge_dropdown, passcode_input],
            outputs=[output_html],
        )

    return demo


demo = build_app()

if __name__ == "__main__":
    # Small queue = spend guard: at most 2 panels run at once, 16 may wait.
    demo.queue(max_size=16, default_concurrency_limit=2)
    demo.launch(theme=THEME, css=CONTROLS_CSS,
                server_name=os.getenv("GRADIO_SERVER_NAME", "localhost"),
                server_port=int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860"))))
