"""AITrustDesk web UI (Streamlit).

    streamlit run app.py

DEMO ONLY: the visitor picks their own role. That is acceptable only because the
Helix Dynamics dataset is fictional. With real documents, the role must come from
an authenticated identity on the server, never from the visitor.

Each visitor pastes their own Cohere API key, which is used only for their session.
The app never reads a key from .env, the environment or Streamlit secrets. If no
index exists, the first valid key builds it.
"""
from __future__ import annotations

import hashlib
import logging
import random
from pathlib import Path

import cohere
import streamlit as st

from qa_engine import REFUSAL, QAEngine
from rag_pipeline import ROLES, HybridRetriever, build_index, load_config

log = logging.getLogger("aitrustdesk.app")

MAX_HISTORY = 20

ROLE_LABELS = {
    "intern": "Intern",
    "employee": "Employee",
    "engineer": "Engineer",
    "hr": "HR",
    "legal": "Legal",
    "finance": "Finance",
    "exec": "Executive",
}

COMPANY = "Helix Dynamics"

EXAMPLES = {
    "Open to everyone": [
        "What is the daily meal limit when travelling?",
        "How many days of PTO do full-time employees get each year?",
        "What is the mileage reimbursement rate for using my own car?",
        "On which days of the month do we get paid?",
        "What is the minimum password length?",
        "When does a VPN session expire?",
        "How many company holidays are there in 2027?",
    ],
    "Restricted: try a low and a high role": [
        "What was Q3 revenue?",
        "What is the salary band for an L3 Software Engineer II?",
        "What is the FY2027 revenue forecast?",
        "What was the critical finding in the 2026 penetration test?",
        "What is the total contract value of the Orbitline Logistics agreement?",
        "How much is the on-call stipend?",
    ],
    "Not in the documents": [
        "Can I bring my dog to the office?",
        "What was Q4 2026 revenue?",
    ],
}

st.set_page_config(page_title=f"{COMPANY} · AITrustDesk", page_icon="🔐", layout="wide")


EXAMPLE_ICONS = {"Open to everyone": "🌐", "Restricted: try a low and a high role": "🔒",
                 "Not in the documents": "❔"}
ICON_FOR = {q: EXAMPLE_ICONS[g] for g, qs in EXAMPLES.items() for q in qs}
SUGGESTIONS_SHOWN = {"Open to everyone": 3, "Restricted: try a low and a high role": 2,
                     "Not in the documents": 1}

# Static styling only: no visitor input is ever interpolated into this.
STYLE = """
<style>
.hero {
  background: linear-gradient(120deg, #4338CA 0%, #7C3AED 55%, #DB2777 100%);
  border-radius: 18px; padding: 22px 28px; color: #fff;
  box-shadow: 0 10px 30px -12px rgba(67, 56, 202, .55);
}
.hero-title { font-size: 2rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.15; }
.hero-sub { opacity: .9; margin-top: 4px; font-size: .95rem; }
.side-brand {
  font-weight: 800; font-size: 1.3rem; letter-spacing: -.01em;
  background: linear-gradient(90deg, #4338CA, #DB2777);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.suggest-title { font-weight: 600; color: #4338CA; margin: 4px 0 -6px; }
.empty-card {
  border: 1px dashed #C7D2FE; background: #EEF2FF; border-radius: 14px;
  padding: 18px 22px; color: #3730A3; margin-top: 8px;
}
/* Streamlit's "Press Enter to apply" hint overlaps a masked key; the Connect button replaces it. */
[data-testid="InputInstructions"] { display: none; }
[data-testid="stChatMessage"] {
  background: #FFFFFF; border: 1px solid #E0E7FF; border-radius: 14px;
  box-shadow: 0 2px 8px -4px rgba(30, 27, 75, .12);
}
</style>
"""


def suggestions() -> list[str]:
    """A small, reshuffleable mix of questions from each group."""
    rng = random.Random(st.session_state.suggest_seed)
    return [q for g, n in SUGGESTIONS_SHOWN.items() for q in rng.sample(EXAMPLES[g], n)]


def on_suggest() -> None:
    picked = st.session_state.get("suggest")
    if picked:
        st.session_state.pending = picked
    st.session_state.suggest = None


def md(text: str) -> str:
    """Escape `$` so Streamlit does not render amounts like $48.2 ... $21.4 as LaTeX."""
    return text.replace("$", r"\$")


# --------------------------------------------------------------------------- #
# Engines and keys
#
# The app uses only the Cohere key each visitor pastes into the sidebar. It never
# reads one from .env, the environment or Streamlit secrets. Every Cohere client
# is created from the pasted key and passed explicitly through the pipeline, so
# the pipeline's own environment fallback is never reached. The key lives only in
# that visitor's session memory: it is never written to disk, logged or shared.
# --------------------------------------------------------------------------- #

COHERE_KEYS_URL = "https://dashboard.cohere.com/api-keys"


class KeyRejected(Exception):
    pass


@st.cache_resource(show_spinner="Building the search index (first start only)…")
def ensure_index(_client) -> None:
    """Build the index once per server if none exists, with whichever key is available."""
    cfg = load_config()
    if not (Path(cfg["index_dir"]) / "chunks.json").exists():
        build_index(cfg, client=_client, verbose=False)


def make_engine(client) -> QAEngine:
    ensure_index(client)
    cfg = load_config()
    # Traces stay off on the server: they would store every visitor's question on disk.
    return QAEngine(cfg, client=client, retriever=HybridRetriever(cfg, client=client), write_traces=False)


def key_fp(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def get_user_engine(key: str) -> QAEngine:
    """One engine per session, rebuilt only when the visitor changes their key."""
    fp = key_fp(key)
    if st.session_state.get("bad_key_fp") == fp:
        raise KeyRejected
    if st.session_state.get("user_engine_fp") != fp:
        client = cohere.ClientV2(api_key=key)
        try:
            client.models.list(page_size=1)  # free call: is the key valid?
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status_code", None) in (401, 403):
                st.session_state.bad_key_fp = fp
                raise KeyRejected from None
            raise
        st.session_state.user_engine = make_engine(client)
        st.session_state.user_engine_fp = fp
    return st.session_state.user_engine


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def render_answer(entry: dict) -> None:
    out, trace = entry["out"], entry["trace"]
    if out["grounded"]:
        st.markdown(md(out["answer"]))
    else:
        st.info(md(out["answer"]), icon="🚫")
    st.caption(f"Role: {ROLE_LABELS[entry['role']]} · trace `{out['trace_id']}` · "
               f"{trace['latency_ms'].get('total_ms', 0):,.0f} ms")

    if out["citations"]:
        with st.expander(f"Sources ({len(out['citations'])})"):
            for c in out["citations"]:
                st.markdown(f"**[{c['ref']}] {md(c['title'])}** · `{c['chunk_id']}`")
                st.caption(md(c["excerpt"]))

    with st.expander("Trace"):
        st.markdown("**Access filter applied inside retrieval**")
        st.code(str(trace.get("access_filter")), language="text")
        results = trace.get("retrieval", {}).get("results", [])
        if results:
            st.markdown("**Retrieved chunks**")
            st.dataframe(
                [{k: r[k] for k in ("doc_id", "heading_path", "semantic_score",
                                    "keyword_score", "rerank_score")} for r in results],
                hide_index=True, width="stretch",
            )
        st.markdown("**Latency (ms)**")
        st.json(trace.get("latency_ms", {}), expanded=False)
        if trace.get("refusal_reason"):
            st.caption(f"Refusal reason: `{trace['refusal_reason']}`")


def ask(question: str, role: str, engine: QAEngine) -> None:
    try:
        out, trace = engine.answer_with_trace(question, role)
    except Exception:  # noqa: BLE001 - never show internals to the visitor
        log.exception("answer failed")
        out = {"answer": REFUSAL, "citations": [], "grounded": False, "trace_id": "n/a"}
        trace = {"latency_ms": {}, "refusal_reason": "app_error"}
    st.session_state.history.append({"role": role, "question": question, "out": out, "trace": trace})
    del st.session_state.history[:-MAX_HISTORY]


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

st.session_state.setdefault("history", [])

st.session_state.setdefault("suggest_seed", 0)
st.html(STYLE)

head, pick = st.columns([3, 1], vertical_alignment="center")
with head:
    st.html(f"""
    <div class="hero">
      <div class="hero-title">🔐 {COMPANY}</div>
      <div class="hero-sub">AITrustDesk · cited answers from company documents, filtered by your role</div>
    </div>""")
with pick:
    role = st.selectbox("Ask as", ROLES, format_func=ROLE_LABELS.get, index=ROLES.index("employee"))

with st.sidebar:
    st.html('<div class="side-brand">AITrustDesk</div>')
    if st.button("🧹 Clear conversation", width="stretch"):
        st.session_state.history = []

    st.markdown("**🔑 Cohere API key**")
    with st.form("key_form", border=False):
        typed_key = st.text_input(
            "Cohere API key", type="password", key="key_input", label_visibility="collapsed",
            placeholder="Paste your Cohere API key",
            help="Used only for your session, to call Cohere on your behalf. "
                 "It is never saved, logged or shared.",
        )
        saved_key = st.session_state.get("user_key", "")
        connected = bool(saved_key) and st.session_state.get("user_engine_fp") == key_fp(saved_key)
        if st.form_submit_button("✅ Connected" if connected else "Connect",
                                 type="secondary" if connected else "primary", width="stretch"):
            st.session_state.user_key = typed_key.strip()
            st.session_state.just_submitted = True
    user_key = st.session_state.get("user_key", "")
    st.markdown(f"Don't have one? [Get a free Cohere API key ↗]({COHERE_KEYS_URL})")
    key_status = st.empty()

    st.warning(f"**Demo.** {COMPANY} is a fictional company, and you can pick any role. "
               "In a real deployment your role comes from your login.", icon="⚠️")
    st.caption("Each document lists the roles allowed to read it. Restricted text never reaches "
               "the model, and the refusal is the same whether a document is restricted or "
               "doesn't exist.")

engine: QAEngine | None = None
if user_key:
    try:
        with st.spinner("Checking your key…"):
            engine = get_user_engine(user_key)
        if st.session_state.pop("just_submitted", False):
            st.rerun()  # redraw the button as "Connected"
        key_status.caption("🔒 Your key is used only for this session and is never saved.")
    except KeyRejected:
        key_status.error("Cohere rejected this key. Check it and try again.")
    except Exception:  # noqa: BLE001 - never show internals to the visitor
        log.exception("engine startup failed")
        key_status.error("Couldn't reach Cohere. Try again in a moment.")

if engine is None:
    if user_key:
        st.error("Your key couldn't be used. Fix it in the sidebar to continue.")
    else:
        st.info(f"To start, paste your Cohere API key in the sidebar. "
                f"Don't have one? [Get a free key here]({COHERE_KEYS_URL}).", icon="🔑")
    st.stop()

question = st.chat_input(f"Ask a question about {COMPANY}…", max_chars=1000)
question = question or st.session_state.pop("pending", None)
if question:
    with st.spinner("Searching…"):
        ask(question, role, engine)

for entry in st.session_state.history:
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(md(entry["question"]))
    with st.chat_message("assistant", avatar="🔐"):
        if entry.get("busy"):
            st.warning("The demo is busy. Please try again in a minute.")
        else:
            render_answer(entry)

if not st.session_state.history:
    st.html(f"""<div class="empty-card"><b>Ask anything about {COMPANY}' policies, finances or
    systems.</b><br>Answers cite their sources. Switch the <b>Ask as</b> role to see the same question
    answered for one role and refused for another.</div>""")

# Suggestion chips sit at the end of the page, right above the pinned chat input.
chips, more = st.columns([12, 1], vertical_alignment="bottom")
with chips:
    st.pills(
        "Try asking", suggestions(), key="suggest", on_change=on_suggest,
        format_func=lambda q: f"{ICON_FOR[q]} {q}",
        help="🌐 open to every role · 🔒 restricted: compare a low and a high role · ❔ not in the documents",
    )
with more:
    if st.button("🔀", help="Show other suggestions"):
        st.session_state.suggest_seed += 1
        st.rerun()
