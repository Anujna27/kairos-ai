"""KAIROS dashboard built with FastHTML, MonsterUI, and HTMX."""

from __future__ import annotations

import io
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import soundfile as sf
from fasthtml.common import *
from fasthtml.components import Uk_icon
from monsterui.core import Theme
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware

from modules.alerts import EmailConfig, EventStore
from modules.anomaly_detection import MODEL_PATH, model_status, predict_anomaly, train_from_directory
from modules.community_api import build_community_api
from modules.diagnosis import build_diagnosis
from modules.feature_extraction import extract_features_from_audio
from modules.firebase_core import firebase_web_config
from modules.machine_history import MachineHistoryStore

ROOT = Path(__file__).resolve().parent
STATE_PATH = ROOT / "data" / "phone_live_state.json"
DB_PATH = ROOT / "data" / "kairos_events.db"
HISTORY_STORE = MachineHistoryStore(ROOT / "data" / "kairos_history.db")


def UkIcon(icon: str, height: int | None = None, width: int | None = None, stroke_width: int | None = None, cls: str = "", **kwargs: Any) -> Any:
    """Render the icon tag without importing MonsterUI's lxml-backed franken module."""
    return Uk_icon(icon=icon, height=height, width=width, stroke_width=stroke_width, cls=cls, **kwargs)


def Card(*content: Any, cls: str = "", **kwargs: Any) -> Any:
    """Small local card helper matching the dashboard's existing class usage."""
    classes = f"card {cls}".strip()
    return Div(*content, cls=classes, **kwargs)

custom_css = Style("""
:root { --kairos-ink:#07111f; --kairos-cyan:#43d9e8; }
button.btn-primary, a.btn-primary { background:#FF5722 !important; border-color:#FF5722 !important; color:#fff !important; }
button.btn-primary:hover, a.btn-primary:hover { background:#e64a19 !important; border-color:#e64a19 !important; }
.btn-active, .btn-ghost:hover { color:#FF5722 !important; }
.btn-active { background:color-mix(in srgb, #FF5722 13%, transparent) !important; }
.text-primary, a.text-primary { color:#FF5722 !important; }
html, body, button, input, select, textarea { font-family: Helvetica, Arial, sans-serif; }
body { min-height:100vh; background:radial-gradient(circle at 75% -10%, rgba(67,217,232,.13), transparent 32rem), hsl(var(--background)); }
.kairos-shell { max-width:1440px; margin:auto; padding:24px; }
.brand-mark { letter-spacing:.18em; font-size:.78rem; font-weight:800; color:hsl(var(--primary)); }
.kairos-nav-item { transform-origin:left center; transition:transform 160ms cubic-bezier(.22,1,.36,1), background-color 160ms ease; }
.kairos-nav-item:hover { transform:translateX(3px) scale(1.045); }
.kairos-nav-item:focus-visible { transform:translateX(3px) scale(1.045); outline:2px solid hsl(var(--ring)); outline-offset:2px; }
.auth-gate { position:fixed; inset:0; z-index:100; display:grid; place-items:center; background:hsl(var(--background)); }
.auth-card { width:min(420px, calc(100vw - 32px)); }
.hero-grid { display:grid; grid-template-columns:1.5fr 1fr; gap:18px; align-items:stretch; }
.metric-value { font-size:1.8rem; font-weight:800; letter-spacing:-.04em; }
.eyebrow { font-size:.72rem; letter-spacing:.13em; text-transform:uppercase; color:hsl(var(--muted-foreground)); }
.pulse { width:9px; height:9px; border-radius:50%; background:#48d597; display:inline-block; box-shadow:0 0 0 5px rgba(72,213,151,.13); }
.pulse.off { background:#94a3b8; box-shadow:none; }
.score-anomaly { color:#ff647c; font-weight:700; }
.score-normal { color:#48d597; font-weight:700; }
@media(max-width:850px){.hero-grid{grid-template-columns:1fr}.kairos-shell{padding:14px}}
""")


def read_state() -> dict[str, Any]:
    if not STATE_PATH.is_file():
        return {"connected": False}
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if time.time() - float(state.get("updated_at", 0)) > 20:
            state["connected"] = False
        return state
    except (OSError, ValueError, TypeError):
        return {"connected": False}


def events(limit: int = 30) -> list[dict[str, Any]]:
    if not DB_PATH.is_file():
        return []
    store = EventStore(DB_PATH)
    try:
        return store.recent(limit)
    finally:
        store.close()


def status_badge(status: str) -> Span:
    color = "success" if status in {"NORMAL", "TRAINED"} else "destructive" if status == "ANOMALY" else "secondary"
    return Span(status, cls=f"badge badge-{color}")


def stat_card(label: str, value: Any, detail: str = "") -> Any:
    return Card(Div(P(label, cls="eyebrow"), Div(value, cls="metric-value"), P(detail, cls="text-sm text-muted-foreground")), cls="h-full")


def event_table(rows: list[dict[str, Any]]) -> Any:
    if not rows:
        return Card(P("No live events yet. Start the phone monitor to populate this view.", cls="text-muted-foreground"))
    heads = Tr(*[Th(label) for label in ["Time", "Machine", "Result", "Anomaly score", "Email"]])
    body = []
    for row in rows:
        status = str(row.get("status", "—"))
        score = row.get("anomaly_score")
        body.append(Tr(
            Td(str(row.get("timestamp", "—"))),
            Td(str(row.get("machine_id", "—"))),
            Td(status_badge(status)),
            Td(f"{float(score):.4f}" if score is not None else "—", cls="score-anomaly" if status == "ANOMALY" else "score-normal"),
            Td("Sent" if row.get("alert_sent") else "—"),
        ))
    return Table(Thead(heads), Tbody(*body), cls="table table-zebra w-full")


def phone_live_panel() -> Any:
    state = read_state()
    connected = bool(state.get("connected"))
    result = state.get("status", "WAITING")
    return Div(
        Div(
            Div(P("PHONE STREAM", cls="eyebrow"), H2("Wireless acoustic monitor", cls="text-2xl font-bold")),
            Div(Span(cls="pulse" if connected else "pulse off"), Span(" Connected" if connected else " Disconnected", cls="ml-3 text-sm"), cls="flex items-center"),
            cls="flex justify-between items-start gap-4",
        ),
        Div(
            stat_card("Latest result", result, str(state.get("machine_id", "No phone session"))),
            stat_card("Anomaly score", f"{float(state.get('anomaly_score', 0)):.4f}" if state.get("anomaly_score") is not None else "—", "Higher means more unusual"),
            stat_card("Dominant frequency", f"{float(state.get('dominant_frequency', 0)):.1f} Hz" if state.get("dominant_frequency") is not None else "—", "Latest processed window"),
            cls="grid grid-cols-1 sm:grid-cols-3 gap-3 mt-6",
        ),
        A("Open phone microphone page →", href="http://localhost:8000", target="_blank", cls="btn btn-primary mt-6"),
        cls="card p-6 bg-card border border-border shadow-sm",
        id="phone-live-panel",
    )


def layout(content: Any, active: str = "Overview") -> Any:
    links = [("Overview", "/", "home"), ("Acoustic analysis", "/analysis", "waves"), ("Machines", "/machines", "cpu"), ("AI diagnostics", "/ai", "activity"), ("Training", "/training", "settings"), ("Phone monitoring", "/phone", "mic"), ("Live events", "/events", "list"), ("Community", "/community", "users"), ("Alert settings", "/alerts", "bell")]
    firebase_config, _ = firebase_web_config()
    auth_script = Script(f"""
      import {{ initializeApp }} from 'https://www.gstatic.com/firebasejs/11.6.1/firebase-app.js';
      import {{ getAuth, GoogleAuthProvider, browserLocalPersistence, onAuthStateChanged, setPersistence, signInWithPopup, signInWithRedirect, getRedirectResult, signOut }} from 'https://www.gstatic.com/firebasejs/11.6.1/firebase-auth.js';
      const config={json.dumps(firebase_config or {})}, gate=document.getElementById('auth-gate'), shell=document.getElementById('app-shell'), authMessage=document.getElementById('auth-message');
      window.kairosIdToken='';
      window.kairosAuthReady=new Promise(async resolve=>{{
        if(!config.apiKey){{authMessage.textContent='Firebase web configuration is missing.';resolve(false);return}}
        try{{const auth=getAuth(initializeApp(config));await setPersistence(auth,browserLocalPersistence);await getRedirectResult(auth);const show=async user=>{{if(!user){{gate.style.display='grid';shell.style.display='none';resolve(false);return}}window.kairosIdToken=await user.getIdToken();gate.style.display='none';shell.style.display='block';resolve(true)}};onAuthStateChanged(auth,show);document.addEventListener('click',async e=>{{if(e.target.closest('#google-login')){{try{{await signInWithPopup(auth,new GoogleAuthProvider())}}catch(err){{if(['auth/popup-blocked','auth/operation-not-supported-in-this-environment'].includes(err.code))await signInWithRedirect(auth,new GoogleAuthProvider());else authMessage.textContent=err.message}}}}if(e.target.closest('#google-logout')){{await signOut(auth);window.kairosIdToken='';}}}})}}catch(err){{authMessage.textContent=err.message;resolve(false)}}
      }});
    """, type="module")
    return Html(
        Head(Title(f"KAIROS · {active}"), *Theme.blue.headers(), custom_css, Script(src="https://unpkg.com/htmx.org@2.0.4"), Script("""
            (()=>{const root=document.documentElement;const key='kairos-theme';const saved=localStorage.getItem(key);if(saved==='light')root.classList.remove('dark');if(saved==='dark')root.classList.add('dark');document.addEventListener('click',e=>{const b=e.target.closest('#theme-toggle');if(!b)return;const dark=root.classList.toggle('dark');localStorage.setItem(key,dark?'dark':'light');b.setAttribute('aria-label',dark?'Switch to light mode':'Switch to dark mode');});})();
        """)),
        Body(
            Div(Div(Card(H2("KAIROS", cls="text-2xl font-bold"), P("Sign in to continue.", cls="text-muted-foreground"), P(id="auth-message", cls="text-error text-sm min-h-6"), Button("Continue with Google", id="google-login", cls="btn btn-primary w-full mt-4"), cls="auth-card p-8"), cls="auth-gate", id="auth-gate"), Div(
                Div(Span("KAIROS", cls="brand-mark"), Div(Button("Sign out", id="google-logout", cls="btn btn-ghost btn-sm"), Button(UkIcon("sun", height=18, width=18), Span("Theme", cls="sr-only"), id="theme-toggle", aria_label="Switch theme", cls="btn btn-ghost btn-sm ml-2"), cls="ml-auto"), cls="flex items-center py-3"),
                Div(
                    Aside(H3("KAIROS", cls="text-xl font-bold mb-8"), *[A(UkIcon(icon, height=17, width=17), Span(label, cls="ml-2"), href=href, cls=f"kairos-nav-item btn btn-ghost justify-start w-full mb-1 {'btn-active' if label == active else ''}") for label, href, icon in links], cls="hidden md:block w-56"),
                    Main(content, cls="flex-1 min-w-0"),
                    cls="flex gap-8",
                ),
                cls="kairos-shell",
                id="app-shell",
                hidden=True,
            ),
            ),
            auth_script,
        ),
    )


app, rt = fast_app(hdrs=[])
app.mount("/api/community", build_community_api(ROOT / "data" / "kairos_community.db"))


async def firebase_popup_policy(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin-allow-popups"
    return response


app.add_middleware(BaseHTTPMiddleware, dispatch=firebase_popup_policy)


@rt
def index() -> Any:
    rows = events(500)
    state = read_state()
    model = model_status()
    return layout(
        Div(
            Div(P("OVERVIEW", cls="eyebrow"), H1("Overview", cls="text-4xl font-bold tracking-tight"), cls="mb-8"),
            Div(stat_card("Model", status_badge(model["status"]), model["detail"]), stat_card("Live events", len(rows), "Stored on this laptop"), stat_card("Anomalies", sum(r.get("status") == "ANOMALY" for r in rows), "Across recorded windows"), stat_card("Emails sent", sum(bool(r.get("alert_sent")) for r in rows), "Alert notifications"), cls="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-6"),
            Div(phone_live_panel(), cls="mb-6", hx_get="/partials/phone-live", hx_trigger="every 2s", hx_swap="outerHTML"),
            Div(Div(H2("Recent decisions", cls="text-xl font-bold"), A(UkIcon("arrow-right", height=16, width=16), href="/events", aria_label="View all events", cls="text-sm text-primary"), cls="flex justify-between items-center mb-4"), event_table(rows[:10]), cls="card p-6 bg-card border border-border"),
        ),
        "Overview",
    )


@rt
def phone() -> Any:
    return layout(Div(P("PHONE MONITORING", cls="eyebrow"), H1("Phone monitoring", cls="text-4xl font-bold tracking-tight"), phone_live_panel(), Card(H2("Launch checklist", cls="text-xl font-bold"), Ol(Li("Start the FastAPI phone server on port 8000."), Li("Expose port 8000 through an HTTPS tunnel."), Li("Open the HTTPS URL on your phone and grant microphone permission."), Li("Press Start monitoring."), cls="list-decimal ml-5 space-y-2"), cls="mt-6 p-6")), "Phone monitoring")


@rt("/ai")
def ai() -> Any:
    status = model_status()
    return layout(Div(P("AI DIAGNOSTICS", cls="eyebrow"), H1("AI diagnostics", cls="text-4xl font-bold tracking-tight"), Div(stat_card("Status", status_badge(status["status"]), status["detail"]), stat_card("Artifact", MODEL_PATH.name, str(MODEL_PATH)), stat_card("Input schema", "36 features", "MFCC and spectral summaries"), cls="grid grid-cols-1 md:grid-cols-3 gap-4"), Card(H2("Inference pipeline", cls="text-xl font-bold"), Ol(Li("Receive audio from the laptop or phone microphone."), Li("Convert to mono and resample to 22,050 Hz."), Li("Extract the fixed 36-feature schema."), Li("Apply the saved scaler and Isolation Forest."), Li("Return NORMAL or ANOMALY."), cls="list-decimal ml-5 space-y-2"), cls="mt-6 p-6")), "AI diagnostics")


@rt("/training")
def training() -> Any:
    status = model_status()
    return layout(Div(P("MODEL TRAINING", cls="eyebrow"), H1("Training", cls="text-4xl font-bold tracking-tight"), Card(H2("Current model", cls="text-xl font-bold"), Div(status_badge(status["status"]), P(status["detail"], cls="text-sm text-muted-foreground mt-3")), Form(Button("Train from dataset/normal", type="submit", cls="btn btn-primary mt-5"), action="/training/run", method="post"), cls="p-6"), Card(H3("Training data", cls="font-bold"), Ul(Li("Use healthy recordings from the same machine and microphone setup."), Li("Capture varied but healthy operating conditions."), Li("Keep abnormal recordings out of dataset/normal/."), Li("Retraining replaces the saved models/isolation_forest.joblib artifact."), cls="list-disc ml-5 space-y-2"), cls="mt-6 p-6")), "Training")


@rt("/training/run", methods=["POST"])
def training_run() -> Any:
    try:
        summary = train_from_directory(ROOT / "dataset")
        message = Div(P("Training complete", cls="font-bold text-success"), P(f"Used {summary['samples']} healthy recordings. Saved {summary['path']}.", cls="text-sm"), cls="alert alert-success mb-6")
    except Exception as exc:
        message = Div(P("Training failed", cls="font-bold"), P(str(exc), cls="text-sm"), cls="alert alert-error mb-6")
    return layout(Div(message, A(UkIcon("arrow-left", height=16, width=16), Span("Back to training", cls="ml-2"), href="/training", cls="btn btn-primary")), "Training")


@rt("/events")
def events_page() -> Any:
    return layout(Div(P("LIVE EVENTS", cls="eyebrow"), H1("Live events", cls="text-4xl font-bold tracking-tight"), Div(event_table(events(200)), cls="card p-6 bg-card border border-border mt-8")), "Live events")


@rt("/alerts")
def alerts_page() -> Any:
    try:
        config = EmailConfig.from_environment()
        details = Div(
            status_badge("CONFIGURED"),
            P(f"SMTP host: {config.host}:{config.port}", cls="mt-4"),
            P(f"Recipients configured: {len(config.recipients)}", cls="text-sm text-muted-foreground"),
            Ul(*[Li(address) for address in config.recipients], cls="list-disc ml-5 mt-3"),
        )
    except ValueError as exc:
        details = Div(status_badge("NOT CONFIGURED"), P(str(exc), cls="text-sm text-muted-foreground mt-4"))
    return layout(Div(P("ALERT SETTINGS", cls="eyebrow"), H1("Alert settings", cls="text-4xl font-bold tracking-tight"), Card(H2("Email notifications", cls="text-xl font-bold"), details, P("SMTP values are read from environment variables. Passwords are never displayed in this dashboard.", cls="text-sm text-muted-foreground mt-6"), cls="p-6 mt-8"), Card(H3("Supported configuration", cls="font-bold"), Ul(Li("One to three recipient addresses are supported."), Li("Separate recipients with commas or semicolons in ALERT_TO."), Li("SMTP_PASSWORD should be an app password where required by the provider."), cls="list-disc ml-5 space-y-2"), cls="p-6 mt-4")), "Alert settings")


@rt("/community")
def community_page() -> Any:
    config, missing = firebase_web_config()
    config_json = json.dumps(config or {})
    script = """
      const root = document.getElementById('community-root');
      const config = __FIREBASE_CONFIG__;
      let token = '';
      const esc = value => String(value ?? '').replace(/[&<>'\"]/g, character => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','\"':'&quot;'}[character]));
      async function api(path, options = {}) {
        const response = await fetch(path, {...options, headers: {'Content-Type':'application/json', 'Authorization':`Bearer ${token}`, ...(options.headers || {})}});
        const data = await response.json();
        if (!response.ok) throw Error(data.error || data.detail || 'Request failed');
        return data;
      }
      function showError(error) { root.innerHTML = `<p class="text-error">${esc(error.message || error)}</p>`; }
      async function render() {
        const questions = await api('/api/community/questions');
        root.innerHTML = `<div class="flex justify-between items-center mb-5"><h2 class="text-xl font-bold">Questions</h2><button id="ask" class="btn btn-primary">Ask question</button></div><input id="search" class="input input-bordered w-full mb-5" placeholder="Search questions"><div id="list"></div>`;
        const askButton = root.querySelector('#ask');
        const searchInput = root.querySelector('#search');
        const list = root.querySelector('#list');
        const draw = () => {
          const query = searchInput.value.toLowerCase();
          const filtered = questions.filter(question => !query || `${question.title} ${question.description}`.toLowerCase().includes(query));
          list.innerHTML = filtered.length ? filtered.map(question => `<article class="card p-5 mb-3"><h3 class="font-bold">${esc(question.title)}</h3><p class="text-sm text-muted-foreground mt-2">${esc(question.description)}</p><div class="flex gap-3 mt-4"><button class="btn btn-sm" data-like="${question.question_id}">Likes ${question.like_count}</button><button class="btn btn-sm" data-reply="${question.question_id}">Reply</button><span class="text-sm text-muted-foreground">${question.answer_count} answers</span></div></article>`).join('') : '<p class="text-muted-foreground">No questions yet.</p>';
          list.querySelectorAll('[data-like]').forEach(button => button.onclick = async () => { try { await api(`/api/community/questions/${button.dataset.like}/like`, {method:'POST'}); await render(); } catch (error) { showError(error); } });
          list.querySelectorAll('[data-reply]').forEach(button => button.onclick = () => reply(button.dataset.reply));
        };
        searchInput.oninput = draw;
        askButton.onclick = showAskForm;
        draw();
      }
      function showAskForm() {
        root.innerHTML = `<h2 class="text-xl font-bold mb-4">Ask a question</h2><input id="title" class="input input-bordered w-full mb-3" placeholder="Title"><textarea id="description" class="textarea textarea-bordered w-full mb-3" placeholder="Describe the machine or acoustic issue"></textarea><div class="flex gap-3"><button id="post" class="btn btn-primary">Post question</button><button id="cancel" class="btn btn-ghost">Cancel</button></div>`;
        const titleInput = root.querySelector('#title');
        const descriptionInput = root.querySelector('#description');
        root.querySelector('#cancel').onclick = render;
        root.querySelector('#post').onclick = async () => {
          try { await api('/api/community/questions', {method:'POST', body:JSON.stringify({title:titleInput.value, description:descriptionInput.value})}); await render(); }
          catch (error) { showError(error); }
        };
      }
      async function reply(id) {
        const question = await api(`/api/community/questions/${id}`);
        root.innerHTML = `<button id="back" class="btn btn-ghost mb-4">Back</button><h2 class="text-2xl font-bold">${esc(question.title)}</h2><p class="mt-3">${esc(question.description)}</p><div class="mt-6"><textarea id="answer" class="textarea textarea-bordered w-full" placeholder="Write a reply"></textarea><button id="send" class="btn btn-primary mt-3">Post reply</button></div><div class="mt-8">${(question.answers || []).map(answer => `<div class="border-b border-border py-3">${esc(answer.answer_text)}</div>`).join('')}</div>`;
        root.querySelector('#back').onclick = render;
        root.querySelector('#send').onclick = async () => {
          try { await api(`/api/community/questions/${id}/answers`, {method:'POST', body:JSON.stringify({answer_text:root.querySelector('#answer').value})}); await reply(id); }
          catch (error) { showError(error); }
        };
      }
      async function start() {
        const ready = await new Promise(resolve => { const wait = () => window.kairosAuthReady ? window.kairosAuthReady.then(resolve) : setTimeout(wait, 25); wait(); });
        if (!ready) { root.innerHTML = '<p class="text-error">Authentication is required.</p>'; return; }
        token = window.kairosIdToken;
        try { await render(); } catch (error) { showError(error); }
      }
      start();
    """.replace("__FIREBASE_CONFIG__", config_json)
    return layout(Div(P("COMMUNITY", cls="eyebrow"), H1("Community", cls="text-4xl font-bold tracking-tight"), Div(id="community-root", cls="mt-8"), Script(script, type="module")), "Community")


def _waveform_svg(samples: Any, color: str = "#38bdf8", baseline: Any = None) -> Any:
    import numpy as np
    arr = np.asarray(samples, dtype=float).ravel()
    if arr.size == 0:
        return P("No audio samples.", cls="text-sm text-muted-foreground")
    n = 180
    idx = np.linspace(0, arr.size - 1, min(n, arr.size)).astype(int)
    pts = arr[idx]
    peak = max(float(np.max(np.abs(pts))), 1e-6)
    pts = pts / peak
    coords = " ".join(f"{i * (600 / max(len(pts) - 1, 1)):.1f},{50 - v * 42:.1f}" for i, v in enumerate(pts))
    lines = [f'<line x1="0" y1="50" x2="600" y2="50" stroke="currentColor" stroke-opacity="0.2" stroke-width="1"/>']
    if baseline is not None:
        b = np.asarray(baseline, dtype=float).ravel()
        if b.size > 0:
            b_idx = np.linspace(0, b.size - 1, min(n, b.size)).astype(int)
            b_pts = b[b_idx] / max(float(np.max(np.abs(b[b_idx]))), 1e-6)
            b_coords = " ".join(f"{i * (600 / max(len(b_pts) - 1, 1)):.1f},{50 - v * 42:.1f}" for i, v in enumerate(b_pts))
            lines.append(f'<polyline fill="none" stroke="#22c55e" stroke-opacity="0.55" stroke-width="1.5" points="{b_coords}"/>')
    lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.75" points="{coords}"/>')
    return NotStr(f'<svg viewBox="0 0 600 100" class="w-full h-28 rounded bg-base-200/40">{"".join(lines)}</svg>')


def _diagnosis_card(diagnosis: dict[str, Any], result: dict[str, Any], analysis_id: int | None = None, raw_audio: Any = None, proc_audio: Any = None, base_audio: Any = None) -> Any:
    feedback_ui = Div()
    if analysis_id is not None:
        target_id = f"feedback-{analysis_id}"
        feedback_ui = Div(
            P(Strong("Verify this result"), cls="mt-5 mb-2"),
            Div(
                Button("No problem (Normal — add to model)", type="button", cls="btn btn-success btn-sm", hx_post="/analysis/feedback", hx_vals=json.dumps({"analysis_id": analysis_id, "feedback": "normal"}), hx_target=f"#{target_id}"),
                Button("Problem confirmed (Anomaly)", type="button", cls="btn btn-warning btn-sm", hx_post="/analysis/feedback", hx_vals=json.dumps({"analysis_id": analysis_id, "feedback": "anomaly"}), hx_target=f"#{target_id}"),
                cls="flex flex-wrap gap-2",
            ),
            Div(id=target_id, cls="mt-2 text-sm"),
        )
    viz_ui = Div()
    if raw_audio is not None:
        viz_ui = Div(
            H3("Acoustic waveform & baseline comparison", cls="text-xl font-bold mb-3"),
            Div(
                Div(P("Raw audio", cls="text-xs font-semibold mb-1"), _waveform_svg(raw_audio, "#38bdf8")),
                Div(P("Processed audio (DC-removed & normalized)", cls="text-xs font-semibold mb-1"), _waveform_svg(proc_audio, "#a855f7")),
                Div(P("Baseline comparison (green = normal baseline, blue = current)", cls="text-xs font-semibold mb-1"), _waveform_svg(proc_audio, "#38bdf8", baseline=base_audio)),
                cls="grid grid-cols-1 gap-4 mb-6",
            ),
        )
    return Card(
        Div(status_badge(str(result.get("status", "UNKNOWN"))), Span(f"Score: {result.get('score', 0):.4f}", cls="ml-3 text-sm text-muted-foreground"), cls="flex items-center mb-4"),
        viz_ui,
        H3("Preliminary sound diagnosis", cls="text-xl font-bold mb-2"),
        P(diagnosis.get("disclaimer", ""), cls="text-sm text-warning mb-4"),
        Div(
            P(Strong("Possible problem: "), diagnosis.get("possible_problem", "")),
            P(Strong("Component: "), diagnosis.get("component", "")),
            P(Strong("Severity: "), diagnosis.get("severity", "")),
            P(Strong("Confidence: "), diagnosis.get("confidence", "")),
            cls="space-y-1 mb-4",
        ),
        P(Strong("Possible causes"), cls="font-semibold mt-3"),
        Ul(*[Li(c, cls="list-disc ml-5 text-sm") for c in diagnosis.get("possible_causes", [])]),
        P(Strong("Recommended actions"), cls="font-semibold mt-3"),
        Ul(*[Li(a, cls="list-disc ml-5 text-sm") for a in diagnosis.get("recommended_actions", [])]),
        P(diagnosis.get("next_steps", ""), cls="text-sm text-muted-foreground mt-4"),
        feedback_ui,
        cls="p-6 mt-6",
    )


@rt("/analysis")
def analysis_page() -> Any:
    machines = HISTORY_STORE.list_machines()
    options = [Option(f"{m['machine_id']} · {m.get('name', '')}".strip(" ·"), value=m["machine_id"]) for m in machines] or [Option("default-machine", value="default-machine")]
    return layout(
        Div(
            P("ACOUSTIC ANALYSIS", cls="eyebrow"),
            H1("Acoustic analysis", cls="text-4xl font-bold tracking-tight"),
            Card(
                Form(
                    Div(
                        Label("Machine", cls="label font-semibold"),
                        Select(*options, name="machine_id", cls="select select-bordered w-full mb-4"),
                        Label("Audio file (.wav)", cls="label font-semibold"),
                        Input(type="file", name="audio_file", accept=".wav,audio/wav", required=True, cls="file-input file-input-bordered w-full mb-4"),
                        Button("Analyze audio", type="submit", cls="btn btn-primary"),
                    ),
                    hx_post="/analysis/run",
                    hx_target="#analysis-result",
                    hx_encoding="multipart/form-data",
                ),
                cls="p-6 mt-8",
            ),
            Div(id="analysis-result"),
        ),
        "Acoustic analysis",
    )


@rt("/analysis/run", methods=["POST"])
async def analysis_run(request: Request) -> Any:
    form = await request.form()
    machine_id = str(form.get("machine_id") or "default-machine")
    upload = form.get("audio_file")
    if upload is None or not hasattr(upload, "read"):
        return Card(P("Please upload a valid .wav audio file.", cls="text-error"), cls="p-6 mt-6")
    raw = await upload.read()
    try:
        audio, rate = sf.read(io.BytesIO(raw))
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)
        proc_audio = audio - float(audio.mean())
        peak = float(abs(proc_audio).max()) if len(proc_audio) else 0.0
        if peak > 0:
            proc_audio = proc_audio / peak
        base_audio = None
        normal_files = sorted((ROOT / "dataset" / "normal").glob("*.wav"))
        if normal_files:
            base_audio, _ = sf.read(normal_files[0])
            if getattr(base_audio, "ndim", 1) > 1:
                base_audio = base_audio.mean(axis=1)
        features = extract_features_from_audio(audio, int(rate))
        result = predict_anomaly(features)
        diagnosis = build_diagnosis(features, result)
        analysis_id = HISTORY_STORE.record_analysis(machine_id, result, diagnosis, getattr(upload, "filename", "uploaded.wav"))
        clips_dir = ROOT / "data" / "analysis_clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        (clips_dir / f"{analysis_id}.wav").write_bytes(raw)
        return _diagnosis_card(diagnosis, result, analysis_id, raw_audio=audio, proc_audio=proc_audio, base_audio=base_audio)
    except Exception as exc:
        return Card(P(f"Analysis failed: {exc}", cls="text-error"), cls="p-6 mt-6")


@rt("/analysis/feedback", methods=["POST"])
async def analysis_feedback(request: Request) -> Any:
    form = await request.form()
    analysis_id = int(form.get("analysis_id") or 0)
    feedback = str(form.get("feedback") or "").strip().lower()
    if not analysis_id or feedback not in {"normal", "anomaly"}:
        return P("Invalid feedback request.", cls="text-error")
    HISTORY_STORE.add_feedback(analysis_id, feedback="useful", confirmed_problem="Confirmed anomaly" if feedback == "anomaly" else "No problem (Normal)")
    if feedback == "normal":
        clip_path = ROOT / "data" / "analysis_clips" / f"{analysis_id}.wav"
        normal_dir = ROOT / "dataset" / "normal"
        normal_dir.mkdir(parents=True, exist_ok=True)
        if clip_path.exists():
            shutil.copy2(clip_path, normal_dir / f"feedback_{analysis_id}.wav")
        train_from_directory(normal_dir)
        return P("Tagged as Normal, added to dataset/normal/, and retrained model.", cls="text-success")
    return P("Tagged as Problem confirmed (Anomaly). Recorded in history (not added to normal training set).", cls="text-warning")


@rt("/machines")
def machines_page() -> Any:
    machines = HISTORY_STORE.list_machines()
    analyses = HISTORY_STORE.recent_analyses(limit=20)
    machine_rows = [
        Tr(Td(m["machine_id"]), Td(m.get("name", "")), Td(m.get("machine_type", "")), Td(m.get("purchase_date", "") or "—"), Td(m.get("installation_date", "") or "—"), Td(m.get("location", "")), Td(m.get("notes", "")))
        for m in machines
    ] or [Tr(Td("No machines registered yet.", colspan=7, cls="text-muted-foreground"))]
    history_rows = [
        Tr(
            Td(str(a["analysis_id"])),
            Td(a["machine_id"]),
            Td(a["analyzed_at"]),
            Td(status_badge(str(a["prediction"].get("status", "")))),
            Td(a["diagnosis"].get("possible_problem", "")),
            Td(a.get("feedback") or "—"),
        )
        for a in analyses
    ] or [Tr(Td("No analyses recorded yet.", colspan=6, cls="text-muted-foreground"))]
    return layout(
        Div(
            P("MACHINE INFORMATION", cls="eyebrow"),
            H1("Machines & history", cls="text-4xl font-bold tracking-tight"),
            Card(
                H3("Register or update machine", cls="text-xl font-bold mb-4"),
                Form(
                    Div(
                        Input(name="machine_id", placeholder="Machine ID (e.g. pump-01)", required=True, cls="input input-bordered"),
                        Input(name="name", placeholder="Name", required=True, cls="input input-bordered"),
                        Input(name="machine_type", placeholder="Type (e.g. Centrifugal Pump)", required=True, cls="input input-bordered"),
                        Input(name="location", placeholder="Location", cls="input input-bordered"),
                        Div(Label("Purchase date", cls="label text-xs"), Input(name="purchase_date", type="date", cls="input input-bordered w-full")),
                        Div(Label("Installation date", cls="label text-xs"), Input(name="installation_date", type="date", cls="input input-bordered w-full")),
                        Input(name="notes", placeholder="Notes", cls="input input-bordered md:col-span-2"),
                        cls="grid grid-cols-1 md:grid-cols-2 gap-3 mb-4",
                    ),
                    Button("Save machine", type="submit", cls="btn btn-primary"),
                    action="/machines/add",
                    method="post",
                ),
                cls="p-6 mt-8",
            ),
            Card(
                H3("Registered machines", cls="text-xl font-bold mb-4"),
                Table(Thead(Tr(Th("ID"), Th("Name"), Th("Type"), Th("Purchased"), Th("Installed"), Th("Location"), Th("Notes"))), Tbody(*machine_rows), cls="table w-full"),
                cls="p-6 mt-6 overflow-x-auto",
            ),
            Card(
                H3("Recent analyses", cls="text-xl font-bold mb-4"),
                Table(Thead(Tr(Th("ID"), Th("Machine"), Th("Time"), Th("Status"), Th("Preliminary diagnosis"), Th("Feedback"))), Tbody(*history_rows), cls="table w-full"),
                cls="p-6 mt-6 overflow-x-auto",
            ),
        ),
        "Machines",
    )


@rt("/machines/add", methods=["POST"])
async def machines_add(request: Request) -> Any:
    form = await request.form()
    machine_id = str(form.get("machine_id") or "").strip()
    if machine_id:
        HISTORY_STORE.upsert_machine(
            machine_id,
            {
                "name": str(form.get("name") or "").strip(),
                "machine_type": str(form.get("machine_type") or "").strip(),
                "purchase_date": str(form.get("purchase_date") or "").strip(),
                "installation_date": str(form.get("installation_date") or "").strip(),
                "location": str(form.get("location") or "").strip(),
                "notes": str(form.get("notes") or "").strip(),
            },
        )
    return RedirectResponse("/machines", status_code=303)


@rt("/partials/phone-live")
def phone_live_partial() -> Any:
    return phone_live_panel()


@rt("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


if __name__ == "__main__":
    # FastHTML's development reloader spawns a second process. On Windows
    # that extra process can fail under restrictive application policies, so
    # direct startup is single-process by default. Opt in with KAIROS_RELOAD=true.
    reload_enabled = os.getenv("KAIROS_RELOAD", "false" if os.name == "nt" else "true").lower() in {"1", "true", "yes", "on"}
    serve(reload=reload_enabled)
