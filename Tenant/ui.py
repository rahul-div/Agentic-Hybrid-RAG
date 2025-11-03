#!/usr/bin/env python3
"""
FastHTML Interactive Web UI for Multi-Tenant Hybrid RAG System
A comprehensive web interface providing all CLI functionality with modern UI/UX.
"""

import asyncio
import os
import sys
import uuid
import logging
import json
from typing import Optional, Dict, Any, List
from datetime import datetime
import mimetypes

# Add parent directory for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from fasthtml.common import *
    import httpx
    from starlette.responses import JSONResponse, FileResponse
    from starlette.middleware.sessions import SessionMiddleware
except ImportError:
    print("Error: Required dependencies not installed.")
    print("Install with: pip install python-fasthtml httpx python-multipart")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Color scheme and styling
COLORS = {
    "primary": "#2563eb",  # Blue
    "secondary": "#64748b",  # Slate
    "success": "#10b981",  # Green
    "warning": "#f59e0b",  # Amber
    "error": "#ef4444",  # Red
    "background": "#f8fafc",  # Light gray
    "surface": "#ffffff",  # White
    "text": "#1e293b",  # Dark slate
    "text_muted": "#64748b",  # Muted slate
    "border": "#e2e8f0",  # Light border
    "chat_user": "#dbeafe",  # Light blue
    "chat_assistant": "#f0f9ff",  # Very light blue
}

# Global styles
GLOBAL_CSS = Style(f"""
    :root {{
        --primary: {COLORS["primary"]};
        --secondary: {COLORS["secondary"]};
        --success: {COLORS["success"]};
        --warning: {COLORS["warning"]};
        --error: {COLORS["error"]};
        --background: {COLORS["background"]};
        --surface: {COLORS["surface"]};
        --text: {COLORS["text"]};
        --text-muted: {COLORS["text_muted"]};
        --border: {COLORS["border"]};
    }}
    
    * {{
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }}
    
    body {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: var(--background);
        color: var(--text);
        line-height: 1.6;
    }}
    
    .container {{
        max-width: 1200px;
        margin: 0 auto;
        padding: 0 1rem;
    }}
    
    .card {{
        background: var(--surface);
        border-radius: 0.75rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        border: 1px solid var(--border);
    }}
    
    .btn {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.75rem 1.5rem;
        border-radius: 0.5rem;
        font-weight: 500;
        text-decoration: none;
        border: none;
        cursor: pointer;
        transition: all 0.2s;
        font-size: 0.875rem;
    }}
    
    .btn-primary {{
        background: var(--primary);
        color: white;
    }}
    
    .btn-primary:hover {{
        background: #1d4ed8;
        transform: translateY(-1px);
    }}
    
    .btn-secondary {{
        background: var(--secondary);
        color: white;
    }}
    
    .btn-success {{
        background: var(--success);
        color: white;
    }}
    
    .btn-warning {{
        background: var(--warning);
        color: white;
    }}
    
    .btn-danger {{
        background: var(--error);
        color: white;
    }}
    
    .form-group {{
        margin-bottom: 1.5rem;
    }}
    
    .form-label {{
        display: block;
        margin-bottom: 0.5rem;
        font-weight: 500;
        color: var(--text);
    }}
    
    .form-input {{
        width: 100%;
        padding: 0.75rem;
        border: 1px solid var(--border);
        border-radius: 0.5rem;
        font-size: 0.875rem;
        transition: border-color 0.2s;
    }}
    
    .form-input:focus {{
        outline: none;
        border-color: var(--primary);
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1);
    }}
    
    .form-select {{
        width: 100%;
        padding: 0.75rem;
        border: 1px solid var(--border);
        border-radius: 0.5rem;
        background: white;
        font-size: 0.875rem;
    }}
    
    .alert {{
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }}
    
    .alert-success {{
        background: #ecfdf5;
        color: #065f46;
        border: 1px solid #a7f3d0;
    }}
    
    .alert-error {{
        background: #fef2f2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }}
    
    .alert-warning {{
        background: #fffbeb;
        color: #92400e;
        border: 1px solid #fde68a;
    }}
    
    .alert-info {{
        background: #eff6ff;
        color: #1e40af;
        border: 1px solid #bfdbfe;
    }}
    
    .spinner {{
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 2px solid #f3f4f6;
        border-top: 2px solid var(--primary);
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }}
    
    @keyframes spin {{
        0% {{ transform: rotate(0deg); }}
        100% {{ transform: rotate(360deg); }}
    }}
    
    .loading {{
        opacity: 0.6;
        pointer-events: none;
    }}
    
    .chat-container {{
        height: 600px;
        display: flex;
        flex-direction: column;
    }}
    
    .chat-messages {{
        flex: 1;
        overflow-y: auto;
        padding: 1rem;
        display: flex;
        flex-direction: column;
        gap: 1rem;
    }}
    
    .chat-message {{
        max-width: 80%;
        padding: 1rem;
        border-radius: 1rem;
        word-wrap: break-word;
    }}
    
    .chat-message.user {{
        align-self: flex-end;
        background: {COLORS["chat_user"]};
        margin-left: 20%;
    }}
    
    .chat-message.assistant {{
        align-self: flex-start;
        background: {COLORS["chat_assistant"]};
        margin-right: 20%;
    }}
    
    .chat-input {{
        border-top: 1px solid var(--border);
        padding: 1rem;
    }}
    
    .file-upload {{
        border: 2px dashed var(--border);
        border-radius: 0.5rem;
        padding: 2rem;
        text-align: center;
        cursor: pointer;
        transition: border-color 0.2s;
    }}
    
    .file-upload:hover {{
        border-color: var(--primary);
    }}
    
    .file-upload.dragover {{
        border-color: var(--primary);
        background: rgba(37, 99, 235, 0.05);
    }}
    
    .navbar {{
        background: var(--surface);
        border-bottom: 1px solid var(--border);
        padding: 1rem 0;
        margin-bottom: 2rem;
    }}
    
    .navbar-content {{
        display: flex;
        justify-content: between;
        align-items: center;
    }}
    
    .logo {{
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--primary);
        text-decoration: none;
    }}
    
    .nav-links {{
        display: flex;
        gap: 2rem;
        align-items: center;
        margin-left: auto;
    }}
    
    .nav-link {{
        color: var(--text-muted);
        text-decoration: none;
        font-weight: 500;
        transition: color 0.2s;
    }}
    
    .nav-link:hover, .nav-link.active {{
        color: var(--primary);
    }}
    
    .status-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 500;
    }}
    
    .status-authenticated {{
        background: #dcfce7;
        color: #166534;
    }}
    
    .status-unauthenticated {{
        background: #fee2e2;
        color: #991b1b;
    }}
    
    .grid {{
        display: grid;
        gap: 1.5rem;
    }}
    
    .grid-2 {{
        grid-template-columns: repeat(2, 1fr);
    }}
    
    .grid-3 {{
        grid-template-columns: repeat(3, 1fr);
    }}
    
    @media (max-width: 768px) {{
        .grid-2, .grid-3 {{
            grid-template-columns: 1fr;
        }}
        
        .chat-message {{
            max-width: 95%;
        }}
        
        .chat-message.user {{
            margin-left: 5%;
        }}
        
        .chat-message.assistant {{
            margin-right: 5%;
        }}
    }}
    
    .table {{
        width: 100%;
        border-collapse: collapse;
        margin-top: 1rem;
    }}
    
    .table th, .table td {{
        padding: 0.75rem;
        text-align: left;
        border-bottom: 1px solid var(--border);
    }}
    
    .table th {{
        font-weight: 600;
        background: #f8fafc;
    }}
    
    .progress-bar {{
        width: 100%;
        height: 8px;
        background: #e5e7eb;
        border-radius: 4px;
        overflow: hidden;
    }}
    
    .progress-fill {{
        height: 100%;
        background: var(--primary);
        transition: width 0.3s ease;
    }}
    
    .modal {{
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0,0,0,0.5);
        display: flex;
        align-items: center;
        justify-content: center;
        z-index: 1000;
    }}
    
    .modal-content {{
        background: white;
        border-radius: 0.75rem;
        padding: 2rem;
        max-width: 500px;
        width: 90%;
        max-height: 90vh;
        overflow-y: auto;
    }}
""")

# JavaScript for interactivity
GLOBAL_JS = Script("""
    // Global JavaScript functions
    
    // Show/hide loading states
    function showLoading(elementId) {
        const element = document.getElementById(elementId);
        if (element) {
            element.classList.add('loading');
        }
    }
    
    function hideLoading(elementId) {
        const element = document.getElementById(elementId);
        if (element) {
            element.classList.remove('loading');
        }
    }
    
    // File upload drag and drop
    function setupFileUpload() {
        const uploadArea = document.querySelector('.file-upload');
        if (!uploadArea) return;
        
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                const fileInput = document.getElementById('file-input');
                if (fileInput) {
                    fileInput.files = files;
                    fileInput.dispatchEvent(new Event('change'));
                }
            }
        });
    }
    
    // Auto-scroll chat messages
    function scrollChatToBottom() {
        const chatMessages = document.querySelector('.chat-messages');
        if (chatMessages) {
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
    }
    
    // Initialize on page load
    document.addEventListener('DOMContentLoaded', function() {
        setupFileUpload();
    });
    
    // Confirm before page unload (for chat sessions)
    let chatActive = false;
    function setChatActive(active) {
        chatActive = active;
    }
    
    window.addEventListener('beforeunload', function (e) {
        if (chatActive) {
            e.preventDefault();
            e.returnValue = 'Are you sure you want to leave? Your chat session will be lost.';
            return e.returnValue;
        }
    });
""")


class RAGWebApp:
    """Multi-tenant RAG web application using FastHTML."""

    def __init__(self, api_base_url: str = "http://localhost:8000"):
        self.api_base_url = api_base_url.rstrip("/")
        self.app = FastHTML(
            hdrs=(
                Meta(name="viewport", content="width=device-width, initial-scale=1"),
                Link(
                    href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap",
                    rel="stylesheet",
                ),
                GLOBAL_CSS,
                GLOBAL_JS,
            ),
        )

        # Add session middleware after app creation
        self.app.add_middleware(
            SessionMiddleware, secret_key="your-secret-key-change-in-production"
        )
        self.setup_routes()

    def setup_routes(self):
        """Setup all application routes."""

        @self.app.get("/")
        def home(session):
            """Home page with navigation."""
            return self.render_page(
                "Multi-Tenant RAG System", self.render_home(), session
            )

        @self.app.get("/auth")
        def auth_page(session):
            """Authentication page."""
            return self.render_page("Authentication", self.render_auth_form(), session)

        @self.app.post("/auth/login")
        async def login(
            session, tenant_id: str, api_key: str, user_id: str = "web_user"
        ):
            """Handle login."""
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    auth_data = {
                        "tenant_id": tenant_id,
                        "api_key": api_key,
                        "user_id": user_id,
                    }

                    response = await client.post(
                        f"{self.api_base_url}/auth/login", json=auth_data
                    )

                    if response.status_code == 200:
                        auth_result = response.json()

                        # Store in session
                        session["jwt_token"] = auth_result["access_token"]
                        session["tenant_id"] = tenant_id
                        session["user_id"] = user_id
                        session["expires_at"] = auth_result.get("expires_at")

                        return RedirectResponse("/dashboard", status_code=303)
                    else:
                        error = response.json().get("detail", "Authentication failed")
                        return self.render_page(
                            "Authentication",
                            Div(
                                Div(error, cls="alert alert-error"),
                                self.render_auth_form(),
                            ),
                            session,
                        )
            except Exception as e:
                return self.render_page(
                    "Authentication",
                    Div(
                        Div(f"Network error: {str(e)}", cls="alert alert-error"),
                        self.render_auth_form(),
                    ),
                    session,
                )

        @self.app.get("/logout")
        def logout(session):
            """Handle logout."""
            session.clear()
            return RedirectResponse("/", status_code=303)

        @self.app.get("/dashboard")
        def dashboard(session):
            """Main dashboard."""
            if not self.is_authenticated(session):
                return RedirectResponse("/auth", status_code=303)

            return self.render_page(
                "Dashboard", self.render_dashboard(session), session
            )

        @self.app.get("/chat")
        def chat_page(session):
            """Chat interface."""
            if not self.is_authenticated(session):
                return RedirectResponse("/auth", status_code=303)

            return self.render_page(
                "Chat", self.render_chat_interface(session), session
            )

        @self.app.post("/chat/send")
        async def send_message(session, message: str):
            """Send chat message."""
            if not self.is_authenticated(session):
                return JSONResponse({"error": "Not authenticated"}, status_code=401)

            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    headers = {"Authorization": f"Bearer {session['jwt_token']}"}
                    chat_data = {
                        "message": message,
                        "session_id": session.get("chat_session_id", str(uuid.uuid4())),
                    }

                    # Store session ID
                    session["chat_session_id"] = chat_data["session_id"]

                    response = await client.post(
                        f"{self.api_base_url}/chat", json=chat_data, headers=headers
                    )

                    if response.status_code == 200:
                        return JSONResponse(response.json())
                    else:
                        return JSONResponse(
                            {"error": response.json().get("detail", "Chat failed")},
                            status_code=response.status_code,
                        )

            except Exception as e:
                return JSONResponse(
                    {"error": f"Network error: {str(e)}"}, status_code=500
                )

        @self.app.get("/upload")
        def upload_page(session):
            """Document upload page."""
            if not self.is_authenticated(session):
                return RedirectResponse("/auth", status_code=303)

            return self.render_page(
                "Upload Document", self.render_upload_form(), session
            )

        @self.app.post("/upload/document")
        async def upload_document(
            session,
            file,
            ingest_vector: bool = True,
            ingest_graph: bool = True,
            use_bulk_kg: bool = False,
        ):
            """Handle document upload."""
            if not self.is_authenticated(session):
                return {"error": "Not authenticated"}

            try:
                async with httpx.AsyncClient(timeout=300.0) as client:
                    headers = {"Authorization": f"Bearer {session['jwt_token']}"}

                    files = {"file": (file.filename, file.file, file.content_type)}
                    data = {
                        "ingest_vector": str(ingest_vector).lower(),
                        "ingest_graph": str(ingest_graph).lower(),
                        "use_bulk_kg": str(use_bulk_kg).lower(),
                    }

                    response = await client.post(
                        f"{self.api_base_url}/documents",
                        files=files,
                        data=data,
                        headers=headers,
                    )

                    if response.status_code == 200:
                        return response.json()
                    else:
                        return {"error": response.json().get("detail", "Upload failed")}

            except Exception as e:
                return {"error": f"Upload error: {str(e)}"}

        @self.app.get("/search")
        def search_page(session):
            """Search interface."""
            if not self.is_authenticated(session):
                return RedirectResponse("/auth", status_code=303)

            return self.render_page("Search", self.render_search_interface(), session)

        @self.app.post("/search/query")
        async def search_query(
            session,
            query: str,
            search_type: str = "comprehensive",
            limit: int = 10,
            text_weight: float = 0.3,
        ):
            """Handle search query."""
            if not self.is_authenticated(session):
                return {"error": "Not authenticated"}

            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    headers = {"Authorization": f"Bearer {session['jwt_token']}"}
                    search_data = {
                        "query": query,
                        "search_type": search_type,
                        "limit": limit,
                        "text_weight": text_weight,
                    }

                    response = await client.post(
                        f"{self.api_base_url}/search", json=search_data, headers=headers
                    )

                    if response.status_code == 200:
                        return response.json()
                    else:
                        return {"error": response.json().get("detail", "Search failed")}

            except Exception as e:
                return {"error": f"Search error: {str(e)}"}

        @self.app.get("/tenant")
        def tenant_page(session):
            """Tenant management page."""
            if not self.is_authenticated(session):
                return RedirectResponse("/auth", status_code=303)

            return self.render_page(
                "Tenant Info", self.render_tenant_info(session), session
            )

        @self.app.get("/create-tenant")
        def create_tenant_page(session):
            """Create tenant page."""
            return self.render_page(
                "Create Tenant", self.render_create_tenant_form(), session
            )

        @self.app.post("/create-tenant")
        async def create_tenant(
            session,
            name: str,
            email: str,
            region: str = "aws-us-east-1",
            plan: str = "basic",
        ):
            """Handle tenant creation."""
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    tenant_data = {
                        "name": name,
                        "email": email,
                        "region": region,
                        "plan": plan,
                    }

                    response = await client.post(
                        f"{self.api_base_url}/tenants", json=tenant_data
                    )

                    if response.status_code == 200:
                        result = response.json()
                        return self.render_page(
                            "Tenant Created",
                            self.render_tenant_created(result),
                            session,
                        )
                    else:
                        error = response.json().get("detail", "Tenant creation failed")
                        return self.render_page(
                            "Create Tenant",
                            Div(
                                Div(error, cls="alert alert-error"),
                                self.render_create_tenant_form(),
                            ),
                            session,
                        )

            except Exception as e:
                return self.render_page(
                    "Create Tenant",
                    Div(
                        Div(f"Network error: {str(e)}", cls="alert alert-error"),
                        self.render_create_tenant_form(),
                    ),
                    session,
                )

    def is_authenticated(self, session) -> bool:
        """Check if user is authenticated."""
        return session.get("jwt_token") is not None

    def render_page(self, title: str, content, session):
        """Render a complete page with navigation."""
        return Html(
            Head(
                Title(f"{title} - Multi-Tenant RAG"),
                Meta(charset="utf-8"),
                Meta(name="viewport", content="width=device-width, initial-scale=1"),
            ),
            Body(
                self.render_navbar(session),
                Div(content, cls="container", style="min-height: calc(100vh - 120px);"),
            ),
        )

    def render_navbar(self, session):
        """Render navigation bar."""
        nav_links = []

        if self.is_authenticated(session):
            nav_links.extend(
                [
                    A("Dashboard", href="/dashboard", cls="nav-link"),
                    A("Chat", href="/chat", cls="nav-link"),
                    A("Search", href="/search", cls="nav-link"),
                    A("Upload", href="/upload", cls="nav-link"),
                    A("Tenant", href="/tenant", cls="nav-link"),
                    Div(
                        Span("●", style="color: #10b981; margin-right: 0.25rem;"),
                        f"{session.get('user_id', 'User')} ({session.get('tenant_id', 'Unknown')})",
                        cls="status-badge status-authenticated",
                    ),
                    A(
                        "Logout",
                        href="/logout",
                        cls="btn btn-secondary",
                        style="margin-left: 1rem;",
                    ),
                ]
            )
        else:
            nav_links.extend(
                [
                    A("Home", href="/", cls="nav-link"),
                    A("Create Tenant", href="/create-tenant", cls="nav-link"),
                    Div(
                        Span("●", style="color: #ef4444; margin-right: 0.25rem;"),
                        "Not authenticated",
                        cls="status-badge status-unauthenticated",
                    ),
                    A(
                        "Login",
                        href="/auth",
                        cls="btn btn-primary",
                        style="margin-left: 1rem;",
                    ),
                ]
            )

        return Nav(
            Div(
                A("🤖 Hybrid RAG", href="/", cls="logo"),
                Div(*nav_links, cls="nav-links"),
                cls="navbar-content container",
            ),
            cls="navbar",
        )

    def render_home(self):
        """Render home page content."""
        return Div(
            Div(
                H1(
                    "🚀 Multi-Tenant Hybrid RAG System",
                    style="text-align: center; margin-bottom: 2rem;",
                ),
                P(
                    "A powerful hybrid retrieval-augmented generation system with vector search, "
                    "knowledge graphs, and AI chat capabilities across multiple tenants.",
                    style="text-align: center; font-size: 1.125rem; color: var(--text-muted); margin-bottom: 3rem;",
                ),
                Div(
                    Div(
                        Div(
                            H3("🔍 Advanced Search"),
                            P(
                                "Semantic vector search, knowledge graph queries, and hybrid retrieval for precise information discovery."
                            ),
                            cls="card",
                            style="padding: 2rem; height: 100%;",
                        ),
                        Div(
                            H3("💬 AI Chat"),
                            P(
                                "Intelligent conversational interface powered by PydanticAI with context-aware responses."
                            ),
                            cls="card",
                            style="padding: 2rem; height: 100%;",
                        ),
                        Div(
                            H3("📚 Knowledge Graphs"),
                            P(
                                "Automatic relationship extraction and graph-based knowledge representation for complex queries."
                            ),
                            cls="card",
                            style="padding: 2rem; height: 100%;",
                        ),
                        cls="grid grid-3",
                        style="margin-bottom: 3rem;",
                    ),
                    Div(
                        H2("Getting Started", style="margin-bottom: 1.5rem;"),
                        Ol(
                            Li("Create a new tenant account or login to existing one"),
                            Li(
                                "Upload your documents with preferred ingestion options"
                            ),
                            Li(
                                "Start chatting or searching through your knowledge base"
                            ),
                            style="list-style: decimal; margin-left: 2rem; line-height: 2;",
                        ),
                        Div(
                            A(
                                "Create Tenant",
                                href="/create-tenant",
                                cls="btn btn-primary",
                            ),
                            A(
                                "Login",
                                href="/auth",
                                cls="btn btn-secondary",
                                style="margin-left: 1rem;",
                            ),
                            style="margin-top: 2rem; text-align: center;",
                        ),
                        cls="card",
                        style="padding: 2rem;",
                    ),
                ),
                style="max-width: 800px; margin: 0 auto;",
            )
        )

    def render_auth_form(self):
        """Render authentication form."""
        return Div(
            Div(
                H2(
                    "🔐 Authentication",
                    style="text-align: center; margin-bottom: 2rem;",
                ),
                Form(
                    Div(
                        Label("Tenant ID", cls="form-label"),
                        Input(
                            name="tenant_id",
                            type="text",
                            required=True,
                            cls="form-input",
                            placeholder="Enter your tenant ID",
                        ),
                        cls="form-group",
                    ),
                    Div(
                        Label("API Key", cls="form-label"),
                        Input(
                            name="api_key",
                            type="password",
                            required=True,
                            cls="form-input",
                            placeholder="Enter your API key",
                        ),
                        cls="form-group",
                    ),
                    Div(
                        Label("User ID (optional)", cls="form-label"),
                        Input(
                            name="user_id",
                            type="text",
                            value="web_user",
                            cls="form-input",
                            placeholder="Enter user ID",
                        ),
                        cls="form-group",
                    ),
                    Button(
                        "Login",
                        type="submit",
                        cls="btn btn-primary",
                        style="width: 100%;",
                    ),
                    method="post",
                    action="/auth/login",
                ),
                P(
                    "Don't have an account? ",
                    A("Create a new tenant", href="/create-tenant"),
                    style="text-align: center; margin-top: 1.5rem;",
                ),
                cls="card",
                style="padding: 2rem; max-width: 400px; margin: 0 auto;",
            )
        )

    def render_dashboard(self, session):
        """Render main dashboard."""
        return Div(
            H1(
                f"Welcome, {session.get('user_id', 'User')}!",
                style="margin-bottom: 2rem;",
            ),
            Div(
                Div(
                    H3("💬 Chat"),
                    P("Start a conversation with your AI assistant"),
                    A("Open Chat", href="/chat", cls="btn btn-primary"),
                    cls="card",
                    style="padding: 2rem;",
                ),
                Div(
                    H3("🔍 Search"),
                    P("Search through your documents and knowledge base"),
                    A("Start Searching", href="/search", cls="btn btn-primary"),
                    cls="card",
                    style="padding: 2rem;",
                ),
                Div(
                    H3("📄 Upload"),
                    P("Add new documents to your knowledge base"),
                    A("Upload Document", href="/upload", cls="btn btn-primary"),
                    cls="card",
                    style="padding: 2rem;",
                ),
                Div(
                    H3("ℹ️ Tenant Info"),
                    P("View your tenant information and settings"),
                    A("View Details", href="/tenant", cls="btn btn-secondary"),
                    cls="card",
                    style="padding: 2rem;",
                ),
                cls="grid grid-2",
            ),
        )

    def render_chat_interface(self, session):
        """Render chat interface."""
        return Div(
            H1("💬 AI Assistant", style="margin-bottom: 1rem;"),
            P(
                f"Chat as {session.get('user_id')} in tenant {session.get('tenant_id')}",
                style="color: var(--text-muted); margin-bottom: 2rem;",
            ),
            Div(
                Div(
                    Div(
                        Div(
                            Div(
                                "🤖", style="font-size: 1.5rem; margin-bottom: 0.5rem;"
                            ),
                            Strong("Assistant"),
                            P(
                                "Hello! I'm your AI assistant. I can help you search through your documents, answer questions, and provide insights based on your knowledge base. What would you like to know?"
                            ),
                            cls="chat-message assistant",
                        ),
                        id="chat-messages",
                        cls="chat-messages",
                    ),
                    Div(
                        Form(
                            Div(
                                Input(
                                    id="message-input",
                                    name="message",
                                    type="text",
                                    placeholder="Type your message...",
                                    cls="form-input",
                                    style="margin-right: 0.5rem; flex: 1;",
                                    autocomplete="off",
                                ),
                                Button("Send", type="submit", cls="btn btn-primary"),
                                style="display: flex; gap: 0.5rem;",
                            ),
                            id="chat-form",
                            method="post",
                            action="/chat/send",
                            style="width: 100%;",
                        ),
                        cls="chat-input",
                    ),
                    cls="chat-container card",
                ),
                # Chat JavaScript
                Script("""
                    setChatActive(true);
                    
                    document.getElementById('chat-form').addEventListener('submit', async function(e) {
                        e.preventDefault();
                        
                        const messageInput = document.getElementById('message-input');
                        const message = messageInput.value.trim();
                        
                        if (!message) return;
                        
                        // Clear input
                        messageInput.value = '';
                        
                        // Add user message
                        addMessage('user', message);
                        
                        // Add loading message
                        const loadingId = addMessage('assistant', 'Thinking...', true);
                        
                        try {
                            const formData = new FormData();
                            formData.append('message', message);
                            
                            const response = await fetch('/chat/send', {
                                method: 'POST',
                                body: formData
                            });
                            
                            const result = await response.json();
                            
                            // Remove loading message
                            document.getElementById(loadingId).remove();
                            
                            if (result.error) {
                                addMessage('assistant', 'Error: ' + result.error);
                            } else {
                                let responseText = result.response || 'No response available';
                                
                                // Add metadata if available
                                if (result.tools_used && result.tools_used.length > 0) {
                                    responseText += '\\n\\n🔧 Tools used: ' + result.tools_used.join(', ');
                                }
                                
                                if (result.sources && result.sources.length > 0) {
                                    responseText += '\\n\\n📚 Found ' + result.sources.length + ' relevant sources';
                                }
                                
                                if (result.execution_time) {
                                    responseText += '\\n\\n⏱️ Response time: ' + result.execution_time.toFixed(2) + 's';
                                }
                                
                                addMessage('assistant', responseText);
                            }
                            
                        } catch (error) {
                            // Remove loading message
                            document.getElementById(loadingId).remove();
                            addMessage('assistant', 'Network error: ' + error.message);
                        }
                        
                        messageInput.focus();
                    });
                    
                    function addMessage(role, content, isLoading = false) {
                        const messagesContainer = document.getElementById('chat-messages');
                        const messageId = 'msg-' + Date.now() + '-' + Math.random().toString(36).substr(2, 9);
                        
                        const messageDiv = document.createElement('div');
                        messageDiv.id = messageId;
                        messageDiv.className = `chat-message ${role}`;
                        
                        if (isLoading) {
                            messageDiv.innerHTML = `
                                <div style="display: flex; align-items: center; gap: 0.5rem;">
                                    <div class="spinner"></div>
                                    <span>${content}</span>
                                </div>
                            `;
                        } else {
                            const icon = role === 'user' ? '🧑' : '🤖';
                            const roleText = role === 'user' ? 'You' : 'Assistant';
                            messageDiv.innerHTML = `
                                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">${icon}</div>
                                <strong>${roleText}</strong>
                                <p style="margin-top: 0.5rem; white-space: pre-wrap;">${content}</p>
                            `;
                        }
                        
                        messagesContainer.appendChild(messageDiv);
                        scrollChatToBottom();
                        
                        return messageId;
                    }
                    
                    // Focus input on load
                    document.getElementById('message-input').focus();
                """),
            ),
        )

    def render_upload_form(self):
        """Render document upload form."""
        return Div(
            H1("📄 Upload Document", style="margin-bottom: 2rem;"),
            Div(
                Form(
                    Div(
                        Label("Select Document", cls="form-label"),
                        Div(
                            Input(
                                id="file-input",
                                name="file",
                                type="file",
                                required=True,
                                style="display: none;",
                            ),
                            Div(
                                Div(
                                    "📁", style="font-size: 3rem; margin-bottom: 1rem;"
                                ),
                                P(
                                    "Click to select file or drag and drop",
                                    style="margin-bottom: 0.5rem;",
                                ),
                                P(
                                    "Supported formats: TXT, MD, PDF, DOCX",
                                    style="color: var(--text-muted); font-size: 0.875rem;",
                                ),
                                cls="file-upload",
                                onclick="document.getElementById('file-input').click()",
                            ),
                        ),
                        cls="form-group",
                    ),
                    Div(
                        H3("Ingestion Options", style="margin-bottom: 1rem;"),
                        Div(
                            Input(
                                id="ingest_vector",
                                name="ingest_vector",
                                type="checkbox",
                                checked=True,
                                style="margin-right: 0.5rem;",
                            ),
                            Label(
                                "🗃️ Vector Database (for semantic search)",
                                for_="ingest_vector",
                            ),
                            style="margin-bottom: 0.5rem;",
                        ),
                        Div(
                            Input(
                                id="ingest_graph",
                                name="ingest_graph",
                                type="checkbox",
                                checked=True,
                                style="margin-right: 0.5rem;",
                            ),
                            Label(
                                "🕸️ Knowledge Graph (for relationships)",
                                for_="ingest_graph",
                            ),
                            style="margin-bottom: 0.5rem;",
                        ),
                        Div(
                            Input(
                                id="use_bulk_kg",
                                name="use_bulk_kg",
                                type="checkbox",
                                style="margin-right: 0.5rem;",
                            ),
                            Label(
                                "⚡ Use Bulk Mode (faster knowledge graph processing)",
                                for_="use_bulk_kg",
                            ),
                            style="margin-bottom: 1rem;",
                        ),
                        Div(
                            P(
                                "• Vector Database: Fast semantic similarity search",
                                style="font-size: 0.875rem; color: var(--text-muted);",
                            ),
                            P(
                                "• Knowledge Graph: Entity and relationship extraction",
                                style="font-size: 0.875rem; color: var(--text-muted);",
                            ),
                            P(
                                "• Bulk Mode: Optimized batch processing for large documents",
                                style="font-size: 0.875rem; color: var(--text-muted);",
                            ),
                        ),
                        cls="form-group",
                    ),
                    Button(
                        "Upload Document",
                        type="submit",
                        cls="btn btn-primary",
                        style="width: 100%;",
                    ),
                    id="upload-form",
                    method="post",
                    action="/upload/document",
                    enctype="multipart/form-data",
                ),
                Div(id="upload-result", style="margin-top: 2rem;"),
                cls="card",
                style="padding: 2rem; max-width: 600px; margin: 0 auto;",
            ),
            # Upload JavaScript
            Script("""
                document.getElementById('upload-form').addEventListener('submit', async function(e) {
                    e.preventDefault();
                    
                    const formData = new FormData(this);
                    const resultDiv = document.getElementById('upload-result');
                    
                    // Show loading
                    resultDiv.innerHTML = `
                        <div class="alert alert-info">
                            <div style="display: flex; align-items: center; gap: 0.5rem;">
                                <div class="spinner"></div>
                                <span>Uploading and processing document...</span>
                            </div>
                        </div>
                    `;
                    
                    try {
                        const response = await fetch('/upload/document', {
                            method: 'POST',
                            body: formData
                        });
                        
                        const result = await response.json();
                        
                        if (result.error) {
                            resultDiv.innerHTML = `
                                <div class="alert alert-error">
                                    <strong>Upload Failed:</strong> ${result.error}
                                </div>
                            `;
                        } else {
                            const vectorStatus = result.vector_stored ? '✅' : '❌';
                            const graphStatus = result.graph_stored ? '✅' : '❌';
                            
                            resultDiv.innerHTML = `
                                <div class="alert alert-success">
                                    <strong>Upload Successful!</strong>
                                    <div style="margin-top: 1rem;">
                                        <table class="table" style="margin: 0;">
                                            <tr><td><strong>Document ID:</strong></td><td>${result.document_id}</td></tr>
                                            <tr><td><strong>Filename:</strong></td><td>${result.filename}</td></tr>
                                            <tr><td><strong>Chunks Created:</strong></td><td>${result.chunks_created}</td></tr>
                                            <tr><td><strong>Vector Database:</strong></td><td>${vectorStatus}</td></tr>
                                            <tr><td><strong>Knowledge Graph:</strong></td><td>${graphStatus}</td></tr>
                                            <tr><td><strong>Processing Time:</strong></td><td>${(result.processing_time_ms / 1000).toFixed(2)}s</td></tr>
                                        </table>
                                    </div>
                                </div>
                            `;
                            
                            // Reset form
                            this.reset();
                        }
                        
                    } catch (error) {
                        resultDiv.innerHTML = `
                            <div class="alert alert-error">
                                <strong>Network Error:</strong> ${error.message}
                            </div>
                        `;
                    }
                });
                
                // File input change handler
                document.getElementById('file-input').addEventListener('change', function(e) {
                    const file = e.target.files[0];
                    if (file) {
                        const uploadDiv = document.querySelector('.file-upload');
                        uploadDiv.innerHTML = `
                            <div style="color: var(--primary);">
                                <div style="font-size: 2rem; margin-bottom: 0.5rem;">📄</div>
                                <p><strong>${file.name}</strong></p>
                                <p style="font-size: 0.875rem; color: var(--text-muted);">${(file.size / 1024).toFixed(1)} KB</p>
                            </div>
                        `;
                    }
                });
            """),
        )

    def render_search_interface(self):
        """Render search interface."""
        return Div(
            H1("🔍 Advanced Search", style="margin-bottom: 2rem;"),
            Div(
                Form(
                    Div(
                        Div(
                            Label("Search Query", cls="form-label"),
                            Input(
                                id="search-query",
                                name="query",
                                type="text",
                                required=True,
                                cls="form-input",
                                placeholder="Enter your search query...",
                            ),
                            cls="form-group",
                        ),
                        style="flex: 1;",
                    ),
                    Div(
                        Div(
                            Label("Search Type", cls="form-label"),
                            Select(
                                Option(
                                    "Comprehensive (Vector + Graph + Hybrid)",
                                    value="comprehensive",
                                    selected=True,
                                ),
                                Option(
                                    "Vector Search (Semantic similarity)",
                                    value="vector",
                                ),
                                Option(
                                    "Graph Search (Facts and relationships)",
                                    value="graph",
                                ),
                                Option(
                                    "Hybrid Search (Vector + keyword matching)",
                                    value="hybrid",
                                ),
                                name="search_type",
                                cls="form-select",
                            ),
                            cls="form-group",
                        ),
                        Div(
                            Label("Result Limit", cls="form-label"),
                            Input(
                                name="limit",
                                type="number",
                                value="10",
                                min="1",
                                max="50",
                                cls="form-input",
                            ),
                            cls="form-group",
                        ),
                        style="display: flex; gap: 1rem;",
                    ),
                    Div(
                        Label("Text Weight (for hybrid search)", cls="form-label"),
                        Input(
                            name="text_weight",
                            type="range",
                            min="0",
                            max="1",
                            step="0.1",
                            value="0.3",
                            cls="form-input",
                        ),
                        cls="form-group",
                        id="text-weight-group",
                        style="display: none;",
                    ),
                    Button(
                        "Search",
                        type="submit",
                        cls="btn btn-primary",
                        style="width: 100%;",
                    ),
                    id="search-form",
                ),
                Div(id="search-results", style="margin-top: 2rem;"),
                cls="card",
                style="padding: 2rem;",
            ),
            # Search JavaScript
            Script("""
                document.getElementById('search-form').addEventListener('submit', async function(e) {
                    e.preventDefault();
                    
                    const formData = new FormData(this);
                    const resultsDiv = document.getElementById('search-results');
                    const query = formData.get('query');
                    
                    // Show loading
                    resultsDiv.innerHTML = `
                        <div class="alert alert-info">
                            <div style="display: flex; align-items: center; gap: 0.5rem;">
                                <div class="spinner"></div>
                                <span>Searching...</span>
                            </div>
                        </div>
                    `;
                    
                    try {
                        const response = await fetch('/search/query', {
                            method: 'POST',
                            body: formData
                        });
                        
                        const result = await response.json();
                        
                        if (result.error) {
                            resultsDiv.innerHTML = `
                                <div class="alert alert-error">
                                    <strong>Search Failed:</strong> ${result.error}
                                </div>
                            `;
                        } else {
                            displaySearchResults(result, query);
                        }
                        
                    } catch (error) {
                        resultsDiv.innerHTML = `
                            <div class="alert alert-error">
                                <strong>Network Error:</strong> ${error.message}
                            </div>
                        `;
                    }
                });
                
                function displaySearchResults(result, query) {
                    const resultsDiv = document.getElementById('search-results');
                    const results = result.results || [];
                    
                    if (results.length === 0) {
                        resultsDiv.innerHTML = `
                            <div class="alert alert-warning">
                                <strong>No Results Found</strong>
                                <p>No documents match your search query: "${query}"</p>
                            </div>
                        `;
                        return;
                    }
                    
                    let html = `
                        <div class="card" style="padding: 1.5rem; margin-bottom: 1.5rem;">
                            <h3>Search Results</h3>
                            <p><strong>Query:</strong> ${query}</p>
                            <p><strong>Found:</strong> ${results.length} results</p>
                            <p><strong>Execution Time:</strong> ${(result.execution_time || 0).toFixed(3)}s</p>
                        </div>
                    `;
                    
                    results.forEach((item, index) => {
                        const score = item.score !== null && item.score !== undefined ? 
                            item.score.toFixed(3) : 'N/A';
                        const content = item.content || 'No content available';
                        const source = item.source || 'Unknown source';
                        
                        html += `
                            <div class="card" style="padding: 1.5rem; margin-bottom: 1rem;">
                                <div style="display: flex; justify-content: between; align-items: center; margin-bottom: 1rem;">
                                    <h4>Result ${index + 1}</h4>
                                    <span style="background: var(--primary); color: white; padding: 0.25rem 0.75rem; border-radius: 1rem; font-size: 0.875rem;">
                                        Score: ${score}
                                    </span>
                                </div>
                                <p style="margin-bottom: 1rem; line-height: 1.6;">${content}</p>
                                <p style="color: var(--text-muted); font-size: 0.875rem;">
                                    <strong>Source:</strong> ${source}
                                </p>
                            </div>
                        `;
                    });
                    
                    resultsDiv.innerHTML = html;
                }
                
                // Show/hide text weight based on search type
                document.querySelector('select[name="search_type"]').addEventListener('change', function(e) {
                    const textWeightGroup = document.getElementById('text-weight-group');
                    if (e.target.value === 'hybrid') {
                        textWeightGroup.style.display = 'block';
                    } else {
                        textWeightGroup.style.display = 'none';
                    }
                });
            """),
        )

    def render_tenant_info(self, session):
        """Render tenant information."""
        return Div(
            H1("ℹ️ Tenant Information", style="margin-bottom: 2rem;"),
            Div(
                Div(
                    H3("Current Session"),
                    Table(
                        Tr(Td("Tenant ID"), Td(session.get("tenant_id", "Unknown"))),
                        Tr(Td("User ID"), Td(session.get("user_id", "Unknown"))),
                        Tr(
                            Td("Session Expires"),
                            Td(session.get("expires_at", "Unknown")),
                        ),
                        cls="table",
                    ),
                    cls="card",
                    style="padding: 2rem; margin-bottom: 1.5rem;",
                ),
                Div(
                    H3("Actions"),
                    Div(
                        A("Dashboard", href="/dashboard", cls="btn btn-primary"),
                        A("Upload Document", href="/upload", cls="btn btn-secondary"),
                        A("Chat", href="/chat", cls="btn btn-secondary"),
                        A("Logout", href="/logout", cls="btn btn-danger"),
                        style="display: flex; gap: 1rem; flex-wrap: wrap;",
                    ),
                    cls="card",
                    style="padding: 2rem;",
                ),
            ),
        )

    def render_create_tenant_form(self):
        """Render create tenant form."""
        return Div(
            Div(
                H2(
                    "➕ Create New Tenant",
                    style="text-align: center; margin-bottom: 2rem;",
                ),
                Form(
                    Div(
                        Label("Tenant Name", cls="form-label"),
                        Input(
                            name="name",
                            type="text",
                            required=True,
                            cls="form-input",
                            placeholder="Enter tenant name",
                        ),
                        cls="form-group",
                    ),
                    Div(
                        Label("Email", cls="form-label"),
                        Input(
                            name="email",
                            type="email",
                            required=True,
                            cls="form-input",
                            placeholder="Enter email address",
                        ),
                        cls="form-group",
                    ),
                    Div(
                        Label("Region", cls="form-label"),
                        Select(
                            Option(
                                "AWS US East 1", value="aws-us-east-1", selected=True
                            ),
                            Option("AWS US West 2", value="aws-us-west-2"),
                            Option("AWS EU West 1", value="aws-eu-west-1"),
                            name="region",
                            cls="form-select",
                        ),
                        cls="form-group",
                    ),
                    Div(
                        Label("Plan", cls="form-label"),
                        Select(
                            Option("Basic", value="basic", selected=True),
                            Option("Pro", value="pro"),
                            Option("Enterprise", value="enterprise"),
                            name="plan",
                            cls="form-select",
                        ),
                        cls="form-group",
                    ),
                    Button(
                        "Create Tenant",
                        type="submit",
                        cls="btn btn-primary",
                        style="width: 100%;",
                    ),
                    method="post",
                ),
                P(
                    "Already have an account? ",
                    A("Login here", href="/auth"),
                    style="text-align: center; margin-top: 1.5rem;",
                ),
                cls="card",
                style="padding: 2rem; max-width: 500px; margin: 0 auto;",
            )
        )

    def render_tenant_created(self, result):
        """Render tenant creation success page."""
        return Div(
            Div(
                Div(
                    "✅",
                    style="font-size: 4rem; text-align: center; margin-bottom: 2rem;",
                ),
                H2(
                    "Tenant Created Successfully!",
                    style="text-align: center; margin-bottom: 2rem;",
                ),
                Table(
                    Tr(Td("Tenant ID"), Td(Strong(result.get("tenant_id", "Unknown")))),
                    Tr(Td("Name"), Td(result.get("tenant_name", "Unknown"))),
                    Tr(Td("Email"), Td(result.get("tenant_email", "Unknown"))),
                    Tr(Td("Region"), Td(result.get("region", "Unknown"))),
                    Tr(Td("Plan"), Td(result.get("plan", "Unknown"))),
                    Tr(Td("Status"), Td(result.get("status", "Unknown"))),
                    Tr(Td("Created"), Td(str(result.get("created_at", "Unknown")))),
                    cls="table",
                    style="margin-bottom: 2rem;",
                ),
                Div(
                    H3("🔑 Your API Key", style="margin-bottom: 1rem;"),
                    Div(
                        Code(
                            f"api_key_{result.get('tenant_id', 'unknown')}",
                            style="background: #f1f5f9; padding: 0.5rem 1rem; border-radius: 0.25rem; font-family: monospace;",
                        ),
                        style="margin-bottom: 1rem;",
                    ),
                    P(
                        "⚠️ Save this API key! You'll need it to authenticate.",
                        style="color: var(--warning); font-weight: 500;",
                    ),
                    cls="alert alert-warning",
                ),
                Div(
                    A("Login Now", href="/auth", cls="btn btn-primary"),
                    A(
                        "Back to Home",
                        href="/",
                        cls="btn btn-secondary",
                        style="margin-left: 1rem;",
                    ),
                    style="text-align: center; margin-top: 2rem;",
                ),
                cls="card",
                style="padding: 2rem; max-width: 600px; margin: 0 auto;",
            )
        )


def create_app(api_base_url: str = "http://localhost:8000"):
    """Create and configure the FastHTML application."""
    return RAGWebApp(api_base_url).app


# Default app instance
app = create_app()

if __name__ == "__main__":
    import uvicorn

    PORT = 8080
    API_URL = os.getenv("API_URL", "http://localhost:8000")

    print(f"🚀 Starting Multi-Tenant RAG Web UI")
    print(f"🌐 Web UI: http://localhost:{PORT}")
    print(f"🔗 API Server: {API_URL}")
    print(f"📝 Make sure your API server is running at {API_URL}")

    uvicorn.run(
        "ui:app",
        host="0.0.0.0",
        port=PORT,
        reload=True,
        reload_dirs=["."],
        log_level="info",
    )
