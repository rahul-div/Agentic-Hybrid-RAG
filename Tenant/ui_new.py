# Powerful FastHTML UI for Multi‑Tenant Hybrid RAG (Pydantic‑AI Agent)
# Single‑file web app that talks to your existing HTTP API (auth, search, chat, upload, health, tenant create)
#
# Requirements:
#   pip install fasthtml httpx python-dotenv uvicorn
# Optional (pretty markdown/code highlighting):
#   (bundled helpers from fasthtml.common are used)
#
# Environment:
#   API_BASE_URL=http://localhost:8000   # your existing backend API
#   APP_TITLE="Hybrid RAG Console"        # optional
#
# Run:
#   python ui.py
#   # or
#   uvicorn ui:app --reload --port 10979

from __future__ import annotations

import os
import json
import asyncio
from typing import List, Dict, Any
from datetime import datetime

from dotenv import load_dotenv
import httpx
from fasthtml.common import (
    FastHTML,
    Title,
    Div,
    H1,
    H2,
    H3,
    P,
    Span,
    Button,
    Input,
    Textarea,
    Form,
    Select,
    Option,
    Label,
    Style,
    Script,
    MarkdownJS,
    HighlightJS,
    Hr,
    Small,
    Table,
    Tr,
    Th,
    Td,
    A,
    Br,
)

load_dotenv(override=True)

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
APP_TITLE = os.getenv("APP_TITLE", "Hybrid RAG Console")

# ---------------------------- Styling ------------------------------------
BASE_CSS = Style(r"""
:root{ --bg:#0b1021; --panel:#111735; --muted:#97a5ff; --txt:#e8ebff; --soft:#1a2150; --accent:#7c9bff }
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font-family:Inter,ui-sans-serif,system-ui,Segoe UI,Roboto,Apple Color Emoji,Noto Color Emoji,EmojiOne Color}
.container{max-width:1100px;margin:0 auto;padding:24px}
.header{display:flex;gap:16px;align-items:center;justify-content:space-between;margin:8px 0 16px}
.brand{display:flex;gap:12px;align-items:center}
.brand .dot{width:12px;height:12px;border-radius:9999px;background:var(--accent);box-shadow:0 0 20px var(--accent)}
.card{background:linear-gradient(180deg,var(--panel),var(--soft));border:1px solid #243;
      padding:18px;border-radius:16px;box-shadow:0 8px 40px rgba(0,0,0,.35)}
.grid{display:grid;gap:16px}
.grid.cols-2{grid-template-columns:1fr 1fr}
.grid.cols-3{grid-template-columns:repeat(3,1fr)}
.row{display:flex;gap:12px;align-items:center}
.row.wrap{flex-wrap:wrap}
input,select,textarea{width:100%;background:#0f1535;color:var(--txt);border:1px solid #2b3475;border-radius:12px;padding:12px;outline:none}
input::placeholder,textarea::placeholder{color:#97a5ff88}
label{font-size:.9em;color:#cdd3ff}
.btn{background:#223079;color:var(--txt);border:1px solid #3d4aa0;border-radius:12px;padding:10px 14px;cursor:pointer;font-weight:600}
.btn.primary{background:var(--accent);color:#0a0d1e;border:0}
.btn.ghost{background:transparent;border:1px solid #2b3475}
.badge{background:#10194a;border:1px solid #2a3a94;border-radius:999px;padding:5px 10px;color:#dfe3ff;font-weight:600}
.kv{display:grid;grid-template-columns:180px 1fr;gap:6px;font-size:.95em}
.kv .k{opacity:.7}
.section-title{display:flex;align-items:center;justify-content:space-between}
.chat-h{
  height: 55vh; overflow:auto; display:flex; flex-direction:column; gap:10px; padding:12px; border-radius:12px;
  background:#0d1330; border:1px solid #2b3475
}
.msg{padding:12px 14px;border-radius:14px;max-width:72%;white-space:pre-wrap}
.msg.user{align-self:flex-end;background:#20307a}
.msg.bot{align-self:flex-start;background:#1b244f}
.mini{opacity:.8;font-size:.85em}
.code{background:#0a0f28;border:1px solid #2b3475;border-radius:10px;padding:12px;white-space:pre-wrap}
.table{width:100%;border-collapse:collapse}
.table th,.table td{border-bottom:1px solid #2b3475;padding:10px;text-align:left}
hr{border:none;border-top:1px solid #263}
.toast{position:fixed;right:20px;bottom:20px;padding:12px 14px;background:#1d254c;border:1px solid #3a4798;border-radius:10px}
.spinner{width:18px;height:18px;border:3px solid rgba(255,255,255,.15);border-top-color:var(--accent);border-radius:999px;display:inline-block;animation:spin 1s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
""")

# ---------------------------- HTML Components -----------------------------


def Navbar():
    return Div(
        Div(
            Div(Span(cls="dot"), H2(APP_TITLE, style="margin:0"), cls="brand"),
            Div(
                A("Home", href="/", cls="btn ghost"),
                A("Login", href="/login", cls="btn ghost"),
                A("Chat", href="/chat", cls="btn ghost"),
                A("Search", href="/search", cls="btn ghost"),
                A("Upload", href="/upload", cls="btn ghost"),
                A("Health", href="/health", cls="btn ghost"),
                A("Tenant Info", href="/tenant/info", cls="btn ghost"),
                A("Create Tenant", href="/tenant/create", cls="btn ghost"),
                cls="row wrap",
            ),
            cls="header",
        ),
        cls="container",
    )


# Small helper to render key/values


def KV(items: Dict[str, Any]):
    rows = []
    for k, v in items.items():
        rows.append(Div(Span(str(k), cls="k"), Span(str(v)), cls="kv"))
    return Div(*rows)


# ---------------------------- Base App ------------------------------------
app = FastHTML(
    hdrs=(
        MarkdownJS(),
        HighlightJS(langs=["python", "bash", "json", "sql"]),
        BASE_CSS,
        # Expose API base url to the client
        Script(f"window.API_BASE_URL = '{API_BASE_URL}';"),
    )
)
rt = app.route


# ---------------------------- Pages ---------------------------------------
@rt("/")
def home():
    return (
        Title(APP_TITLE),
        Navbar(),
        Div(
            Div(
                H1("Welcome 👋"),
                P("This UI talks to your existing Hybrid RAG HTTP API."),
                P(
                    "Use the navbar to authenticate, chat with your Pydantic‑AI agent, search, upload documents, and manage tenants."
                ),
                Div(Span("API:"), Span(API_BASE_URL, cls="badge"), cls="row"),
                cls="card",
            ),
            cls="container",
        ),
    )


# ---------- Login (client fetch -> API, store token in localStorage) -------
LOGIN_JS = Script(r"""
async function doLogin(ev){
  ev.preventDefault();
  const tenant_id = document.getElementById('tenant_id').value.trim();
  const api_key = document.getElementById('api_key').value.trim();
  const user_id = document.getElementById('user_id').value.trim() || 'web_user';
  const status = document.getElementById('login_status');
  status.innerHTML = '<span class="spinner"></span> Authenticating...';
  try{
    const res = await fetch(`${window.API_BASE_URL}/auth/login`,{
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({tenant_id, api_key, user_id})
    });
    const data = await res.json();
    if(!res.ok){ throw new Error(data.detail || 'Auth failed'); }
    const token = data.access_token;
    localStorage.setItem('jwt_token', token);
    localStorage.setItem('tenant_id', tenant_id);
    localStorage.setItem('user_id', user_id);
    status.innerHTML = `✅ Authenticated as <b>${user_id}</b> for <b>${tenant_id}</b>`;
  }catch(err){ status.innerHTML = '❌ '+err.message; }
}
""")


@rt("/login")
def login_page():
    return (
        Title(f"Login • {APP_TITLE}"),
        Navbar(),
        Div(
            Div(
                H2("Authenticate"),
                P(
                    "Your token is stored in browser localStorage and attached to subsequent requests."
                ),
                Form(
                    Div(
                        Label("Tenant ID"),
                        Input(
                            id="tenant_id", placeholder="e.g., e3e4-...", required=True
                        ),
                    ),
                    Div(
                        Label("API Key"),
                        Input(
                            id="api_key",
                            type="password",
                            placeholder="••••••••",
                            required=True,
                        ),
                    ),
                    Div(
                        Label("User ID"),
                        Input(
                            id="user_id", placeholder="optional (defaults to web_user)"
                        ),
                    ),
                    Div(Button("Sign In", cls="btn primary", onclick="doLogin(event)")),
                    id="login_form",
                    cls="grid",
                    style="gap:12px",
                ),
                Div(id="login_status", cls="mini", style="margin-top:6px"),
                Hr(),
                Div(
                    A("Go to Chat", href="/chat", cls="btn"),
                    A("Go to Upload", href="/upload", cls="btn ghost"),
                    cls="row",
                ),
                cls="card",
            ),
            cls="container",
        ),
        LOGIN_JS,
    )


# ----------------------------- Chat ---------------------------------------
CHAT_JS = Script(r"""
function appendMsg(role, text){
  const wrap = document.getElementById('chat_stream');
  const div = document.createElement('div');
  div.className = 'msg '+(role==='User'?'user':'bot');
  div.innerText = text;
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;
}

async function sendChat(ev){
  ev.preventDefault();
  ev.stopPropagation();
  
  const token = localStorage.getItem('jwt_token');
  if(!token){ 
    alert('Please login first.'); 
    return false;
  }
  
  const msgEl = document.getElementById('chat_msg');
  const text = msgEl.value.trim(); 
  if(!text) return false;
  
  // Add user message immediately
  appendMsg('User', text);
  msgEl.value='';
  
  const sessionKey = 'chat_session_id';
  let session_id = localStorage.getItem(sessionKey);
  if(!session_id){ 
    session_id = crypto.randomUUID(); 
    localStorage.setItem(sessionKey, session_id); 
  }
  
  const thinking = document.getElementById('chat_thinking');
  thinking.innerHTML = '<span class="spinner"></span> Agent is thinking…';
  
  try{
    const res = await fetch(`${window.API_BASE_URL}/chat`,{
      method:'POST', 
      headers:{
        'Content-Type':'application/json',
        'Authorization':'Bearer '+token
      },
      body: JSON.stringify({message:text, session_id})
    });
    
    const data = await res.json();
    
    if(!res.ok){ 
      throw new Error(data.detail || 'Chat failed'); 
    }
    
    // Add assistant response
    appendMsg('Assistant', data.response || '(no response)');
    
    // Update metadata
    const meta = document.getElementById('chat_meta');
    let tools = Array.isArray(data.tools_used)? data.tools_used.join(', '): '';
    let sources = Array.isArray(data.sources)? data.sources.length: 0;
    meta.textContent = `⏱ ${Number(data.execution_time||0).toFixed(2)}s  •  Tools: ${tools||'—'}  •  Sources: ${sources}`;
    
  }catch(err){ 
    appendMsg('Assistant', '❌ '+err.message); 
  }
  
  thinking.innerHTML = '';
  msgEl.focus();
  return false;
}

function clearChat(){
  document.getElementById('chat_stream').innerHTML='';
  localStorage.removeItem('chat_session_id');
}

// Handle Enter key in input
document.addEventListener('DOMContentLoaded', function() {
  const chatInput = document.getElementById('chat_msg');
  if(chatInput) {
    chatInput.addEventListener('keydown', function(e) {
      if(e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendChat(e);
      }
    });
  }
});
""")


@rt("/chat")
def chat_page():
    return (
        Title(f"Chat • {APP_TITLE}"),
        Navbar(),
        Div(
            Div(
                Div(
                    Div(
                        H2("Chat with your Agent"),
                        Button("Clear", cls="btn ghost", onclick="clearChat()"),
                        cls="section-title",
                    ),
                    Div(id="chat_stream", cls="chat-h card"),
                    Div(id="chat_thinking", cls="mini", style="margin-top:6px"),
                    Div(id="chat_meta", cls="mini"),
                    Form(
                        Div(
                            Input(
                                id="chat_msg",
                                placeholder="Ask anything about your docs & KG…",
                                autofocus=True,
                            )
                        ),
                        Div(
                            Button(
                                "Send",
                                cls="btn primary",
                                type="button",
                                onclick="sendChat(event)",
                            )
                        ),
                        cls="grid",
                        style="grid-template-columns:1fr auto; gap:10px",
                        onsubmit="sendChat(event); return false;",
                    ),
                    cls="card",
                ),
                cls="grid",
            ),
            cls="container",
        ),
        CHAT_JS,
    )


# ----------------------------- Search -------------------------------------
SEARCH_JS = Script(r"""
async function runSearch(ev){
  ev.preventDefault();
  const token = localStorage.getItem('jwt_token');
  if(!token){ alert('Please login first.'); return; }
  const q = document.getElementById('q').value.trim();
  const st = document.getElementById('st').value;
  const lim = parseInt(document.getElementById('lim').value||'10');
  const tw = parseFloat(document.getElementById('tw').value||'0.3');
  const status = document.getElementById('search_status');
  status.innerHTML = '<span class="spinner"></span> Searching…';
  try{
    const res = await fetch(`${window.API_BASE_URL}/search`,{
      method:'POST', headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
      body: JSON.stringify({query:q, search_type:st, limit:lim, text_weight:tw})
    });
    const data = await res.json();
    if(!res.ok) throw new Error(data.detail||'Search failed');
    renderResults(data);
    status.textContent = `Found ${data.total_results ?? (data.results?data.results.length:0)} results in ${(data.execution_time||0).toFixed(2)}s`;
  }catch(err){
    document.getElementById('results').innerHTML = `<div class="card">❌ ${err.message}</div>`;
    status.textContent = '';
  }
}

function renderResults(payload){
  const rs = (payload && payload.results) ? payload.results : [];
  const rows = rs.map((r,i)=>{
    const content = (r.content||'').slice(0,160).replace(/\n/g,' ');
    const score = (typeof r.score==='number')? r.score.toFixed(3): '—';
    const src = r.source||r.document_title||'—';
    return `<tr><td>${i+1}</td><td>${content}</td><td>${score}</td><td>${src}</td></tr>`
  }).join('');
  const html = `<div class="card"><table class="table"><thead><tr><th>#</th><th>Content</th><th>Score</th><th>Source</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  document.getElementById('results').innerHTML = html;
}
""")


@rt("/search")
def search_page():
    return (
        Title(f"Search • {APP_TITLE}"),
        Navbar(),
        Div(
            Div(
                H2("Advanced Search"),
                Form(
                    Div(
                        Label("Query"),
                        Input(id="q", placeholder="e.g., root cause analysis"),
                    ),
                    Div(
                        Label("Type"),
                        Select(
                            Option("Vector", "vector"),
                            Option("Graph", "graph"),
                            Option("Hybrid", "hybrid", selected=True),
                            Option("Comprehensive", "comprehensive"),
                            id="st",
                        ),
                    ),
                    Div(Label("Limit"), Input(id="lim", value="10")),
                    Div(Label("Text weight (Hybrid)"), Input(id="tw", value="0.3")),
                    Div(
                        Button(
                            "Run Search", cls="btn primary", onclick="runSearch(event)"
                        )
                    ),
                    cls="grid cols-2",
                ),
                Div(id="search_status", cls="mini", style="margin-top:8px"),
                Div(id="results", style="margin-top:12px"),
                cls="card",
            ),
            cls="container",
        ),
        SEARCH_JS,
    )


# ----------------------------- Upload -------------------------------------
UPLOAD_JS = Script(r"""
async function doUpload(ev){
  ev.preventDefault();
  const token = localStorage.getItem('jwt_token');
  if(!token){ alert('Please login first.'); return; }
  const f = document.getElementById('file').files[0];
  if(!f){ alert('Pick a file'); return; }
  const iv = document.getElementById('ingest_vector').checked;
  const ig = document.getElementById('ingest_graph').checked;
  const bulk = document.getElementById('use_bulk').checked;
  const out = document.getElementById('upload_status');
  out.innerHTML = '<span class="spinner"></span> Uploading…';
  const fd = new FormData();
  fd.append('file', f, f.name);
  fd.append('ingest_vector', String(iv));
  fd.append('ingest_graph', String(ig));
  fd.append('use_bulk_kg', String(bulk));
  try{
    const res = await fetch(`${window.API_BASE_URL}/documents`,{
      method:'POST', headers:{'Authorization':'Bearer '+token}, body: fd
    });
    const data = await res.json();
    if(!res.ok) throw new Error(data.detail||'Upload failed');
    const html = `
      <div class="card">
        <div class="kv"><div class="k">Document ID</div><div>${data.document_id}</div></div>
        <div class="kv"><div class="k">Filename</div><div>${data.filename}</div></div>
        <div class="kv"><div class="k">Chunks</div><div>${data.chunks_created}</div></div>
        <div class="kv"><div class="k">Vector Stored</div><div>${data.vector_stored?'✅':'❌'}</div></div>
        <div class="kv"><div class="k">Graph Stored</div><div>${data.graph_stored?'✅':'❌'}</div></div>
      </div>`;
    document.getElementById('upload_result').innerHTML = html;
    out.textContent = 'Done';
  }catch(err){ out.textContent = '❌ '+err.message; }
}
""")


@rt("/upload")
def upload_page():
    return (
        Title(f"Upload • {APP_TITLE}"),
        Navbar(),
        Div(
            Div(
                H2("Upload Document"),
                P("Send a file to your API with vector + KG options."),
                Form(
                    Div(Label("File"), Input(id="file", type="file")),
                    Div(
                        Label(
                            Input(id="ingest_vector", type="checkbox", checked=True),
                            Span(" Ingest to Vector DB"),
                        ),
                        Br(),
                        Label(
                            Input(id="ingest_graph", type="checkbox", checked=True),
                            Span(" Ingest to Knowledge Graph"),
                        ),
                        Br(),
                        Label(
                            Input(id="use_bulk", type="checkbox"),
                            Span(" Use BULK KG (add_episode_bulk)"),
                        ),
                        cls="card",
                    ),
                    Div(Button("Upload", cls="btn primary", onclick="doUpload(event)")),
                ),
                Div(id="upload_status", cls="mini", style="margin-top:8px"),
                Div(id="upload_result", style="margin-top:12px"),
                cls="card",
            ),
            cls="container",
        ),
        UPLOAD_JS,
    )


# ----------------------------- Health -------------------------------------


@rt("/health")
def health_page():
    # Server-side fetch to show quick status
    try:
        data = {}
        with httpx.Client(timeout=5.0) as c:
            r = c.get(f"{API_BASE_URL}/health")
            if r.status_code == 200:
                data = r.json()
        ok = bool(data.get("status") == "ok" or data.get("status") == "healthy")
    except Exception:
        data, ok = {}, False

    return (
        Title(f"Health • {APP_TITLE}"),
        Navbar(),
        Div(
            Div(
                H2("API Health"),
                KV(
                    {
                        "API Base URL": API_BASE_URL,
                        "Status": ("✅ healthy" if ok else "❌ unavailable"),
                        "Version": data.get("version", "n/a"),
                        "Active tenants": data.get("tenant_count", "n/a"),
                    }
                ),
                cls="card",
            ),
            cls="container",
        ),
    )


# ----------------------------- Tenant Info ---------------------------------
TENANT_INFO_JS = Script(r"""
async function loadTenantInfo(){
  const token = localStorage.getItem('jwt_token');
  if(!token){ document.getElementById('ti_result').innerHTML='<div class=card>Please login first.</div>'; return; }
  const out = document.getElementById('ti_status'); out.innerHTML='<span class="spinner"></span> Loading…';
  try{
    const res = await fetch(`${window.API_BASE_URL}/tenants/info`,{ headers:{'Authorization':'Bearer '+token} });
    const data = await res.json();
    if(!res.ok) throw new Error(data.detail||'Failed');
    const meta = data.metadata||{};
    let metaKv = Object.keys(meta).map(k=>`<div class=\"kv\"><div class=\"k\">${k}</div><div>${meta[k]}</div></div>`).join('');
    document.getElementById('ti_result').innerHTML = `
      <div class=\"card\">
        <div class=\"kv\"><div class=\"k\">Tenant ID</div><div>${data.tenant_id||'-'}</div></div>
        <div class=\"kv\"><div class=\"k\">Status</div><div>${data.status||'-'}</div></div>
        <div class=\"kv\"><div class=\"k\">Created At</div><div>${data.created_at||'-'}</div></div>
        ${metaKv}
      </div>`;
    out.textContent='';
  }catch(err){ document.getElementById('ti_result').innerHTML = `<div class=\"card\">❌ ${err.message}</div>`; out.textContent=''; }
}
""")


@rt("/tenant/info")
def tenant_info_page():
    return (
        Title(f"Tenant Info • {APP_TITLE}"),
        Navbar(),
        Div(
            Div(
                H2("Tenant Information"),
                Div(Button("Refresh", cls="btn", onclick="loadTenantInfo()")),
                Div(id="ti_status", cls="mini", style="margin-top:8px"),
                Div(id="ti_result", style="margin-top:12px"),
                Script("loadTenantInfo()"),
                cls="card",
            ),
            cls="container",
        ),
        TENANT_INFO_JS,
    )


# ----------------------------- Tenant Create -------------------------------
TENANT_JS = Script(r"""
async function createTenant(ev){
  ev.preventDefault();
  const name = document.getElementById('t_name').value.trim();
  const email = document.getElementById('t_email').value.trim();
  const region = document.getElementById('t_region').value.trim()||'aws-us-east-1';
  const plan = document.getElementById('t_plan').value.trim()||'basic';
  const out = document.getElementById('t_status');
  out.innerHTML = '<span class="spinner"></span> Creating…';
  try{
    const res = await fetch(`${window.API_BASE_URL}/tenants`,{
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({name, email, region, plan})
    });
    const data = await res.json();
    if(!res.ok) throw new Error(data.detail||'Create failed');
    const html = `
      <div class="card">
        <div class="kv"><div class="k">Tenant ID</div><div>${data.tenant_id}</div></div>
        <div class="kv"><div class="k">Status</div><div>${data.status}</div></div>
        <div class="kv"><div class="k">Region</div><div>${data.region}</div></div>
        <div class="kv"><div class="k">Plan</div><div>${data.plan}</div></div>
      </div>`;
    document.getElementById('t_result').innerHTML = html;
    out.textContent='Done';
  }catch(err){ out.textContent = '❌ '+err.message; }
}
""")


@rt("/tenant/create")
def tenant_create_page():
    return (
        Title(f"Create Tenant • {APP_TITLE}"),
        Navbar(),
        Div(
            Div(
                H2("Create Tenant"),
                Form(
                    Div(Label("Name"), Input(id="t_name", placeholder="Acme Labs")),
                    Div(
                        Label("Email"), Input(id="t_email", placeholder="owner@acme.io")
                    ),
                    Div(Label("Region"), Input(id="t_region", value="aws-us-east-1")),
                    Div(Label("Plan"), Input(id="t_plan", value="basic")),
                    Div(
                        Button(
                            "Create", cls="btn primary", onclick="createTenant(event)"
                        )
                    ),
                    cls="grid cols-2",
                ),
                Div(id="t_status", cls="mini", style="margin-top:8px"),
                Div(id="t_result", style="margin-top:12px"),
                cls="card",
            ),
            cls="container",
        ),
        TENANT_JS,
    )


# ----------------------------- Main ---------------------------------------
if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "10979"))
    print(f"Link: http://localhost:{port}")
    uvicorn.run("ui:app", host="0.0.0.0", port=port, reload=True)
