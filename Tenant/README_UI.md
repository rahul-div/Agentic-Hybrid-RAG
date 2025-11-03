# Multi-Tenant Hybrid RAG Web UI

A beautiful, interactive web interface for your Multi-Tenant Hybrid RAG System built with FastHTML.

## Features

🚀 **Complete CLI Functionality in Web UI**:
- **Authentication**: Secure JWT-based tenant authentication
- **Chat Interface**: Real-time AI assistant with your PydanticAI agent
- **Document Upload**: Drag-and-drop file upload with ingestion options
- **Advanced Search**: Vector, Graph, Hybrid, and Comprehensive search modes
- **Tenant Management**: Create new tenants and view tenant information
- **Multi-Modal Ingestion**: Choose between vector database, knowledge graph, or both

🎨 **Modern UI/UX**:
- Responsive design that works on all devices
- Clean, professional interface with consistent styling
- Real-time chat with typing indicators
- Progress indicators for long-running operations
- File drag-and-drop support
- Session management with confirmation dialogs

⚡ **Performance Optimized**:
- Async/await throughout for non-blocking operations
- Proper error handling and user feedback
- Session-based authentication
- Optimized for bulk knowledge graph ingestion

## Prerequisites

1. **API Server Running**: Make sure your API server is running:
   ```bash
   cd /Users/rahul/Desktop/Hybrid\ RAG/Tenant
   python interactive_multi_tenant_api.py
   ```

2. **Dependencies**: Install the required packages for the web UI.

## Installation & Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements_ui.txt
   ```

2. **Environment Configuration**:
   The web UI connects to your existing API server. By default, it expects the API at `http://localhost:8000`.
   
   If your API runs on a different URL, set the environment variable:
   ```bash
   export API_URL="http://your-api-host:port"
   ```

3. **Start the Web UI**:
   ```bash
   python ui.py
   ```

   The web UI will start at: **http://localhost:8080**

## Usage Guide

### 1. **Create a Tenant** (First Time)
   - Visit http://localhost:8080
   - Click "Create Tenant"
   - Fill in tenant details (name, email, region, plan)
   - Save the generated API key!

### 2. **Authentication**
   - Click "Login" 
   - Enter your Tenant ID and API Key
   - Optionally customize User ID

### 3. **Upload Documents**
   - Go to "Upload" page
   - Drag and drop files or click to select
   - Choose ingestion options:
     - ✅ **Vector Database**: For semantic search
     - ✅ **Knowledge Graph**: For relationship queries  
     - ⚡ **Bulk Mode**: Faster knowledge graph processing
   - Click "Upload Document"

### 4. **Chat with AI Assistant**
   - Go to "Chat" page
   - Ask questions about your uploaded documents
   - The AI will search through both vector database and knowledge graph
   - View sources and execution time for each response

### 5. **Advanced Search**
   - Go to "Search" page
   - Choose search type:
     - **Comprehensive**: All search methods combined
     - **Vector**: Semantic similarity search
     - **Graph**: Facts and relationships
     - **Hybrid**: Vector + keyword matching
   - Set result limit and text weight (for hybrid)
   - View detailed results with scores

### 6. **Tenant Management**
   - View tenant information and session details
   - Access quick links to all features

## Architecture

```
┌─────────────────┐    HTTP/JSON     ┌─────────────────┐
│   FastHTML      │ ◄──────────────► │   FastAPI       │
│   Web UI        │                  │   API Server    │  
│   (Port 8080)   │                  │   (Port 8000)   │
└─────────────────┘                  └─────────────────┘
        │                                      │
        │                                      │
        ▼                                      ▼
┌─────────────────┐                  ┌─────────────────┐
│   Browser       │                  │ PydanticAI      │
│   (User)        │                  │ + Vector DB     │
│                 │                  │ + Knowledge     │
│                 │                  │   Graph         │
└─────────────────┘                  └─────────────────┘
```

## Key Components

### **Authentication Flow**
1. User enters tenant credentials
2. Web UI calls `/auth/login` API endpoint
3. JWT token stored in session
4. All subsequent requests include Bearer token

### **Chat Interface**
- Real-time messaging with async JavaScript
- Typing indicators and message history
- Auto-scroll and responsive design
- Integration with PydanticAI agent via API

### **File Upload**
- Drag-and-drop with visual feedback
- Progress tracking for large files
- Multiple ingestion options
- Real-time status updates

### **Search Interface**
- Multiple search types with dynamic options
- Result formatting with scores and sources
- Pagination and filtering capabilities

## Configuration

### **Environment Variables**
```bash
# API Server URL (default: http://localhost:8000)
export API_URL="http://localhost:8000"

# Web UI Port (default: 8080)
export PORT=8080
```

### **Session Configuration**
Sessions use secure cookies with:
- JWT tokens for API authentication
- Tenant and user information
- Chat session persistence
- Logout confirmation

## Development

### **File Structure**
```
ui.py                 # Main FastHTML application
requirements_ui.txt   # Python dependencies  
README_UI.md         # This documentation
```

### **Key Features**
- **Async Throughout**: All API calls are non-blocking
- **Error Handling**: Comprehensive error messages and fallbacks
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Session Management**: Secure authentication with proper logout
- **Performance**: Optimized for bulk operations and large documents

### **Customization**
The UI uses CSS custom properties (variables) for easy theming:
```css
:root {
    --primary: #2563eb;      /* Blue */
    --success: #10b981;      /* Green */
    --warning: #f59e0b;      /* Amber */
    --error: #ef4444;        /* Red */
    /* ... more colors */
}
```

## Troubleshooting

### **Common Issues**

1. **"Cannot connect to API server"**
   - Ensure API server is running: `python interactive_multi_tenant_api.py`
   - Check API_URL environment variable
   - Verify firewall/network settings

2. **"Authentication failed"**
   - Double-check Tenant ID and API Key
   - Ensure tenant exists and is active
   - Try creating a new tenant

3. **"Upload failed"**
   - Check file size limits
   - Verify file format is supported
   - Ensure proper ingestion options are selected

4. **"Chat not responding"**
   - Check API server logs for errors
   - Verify documents are uploaded and indexed
   - Try refreshing the page and re-authenticating

### **Debug Mode**
To enable detailed logging:
```bash
export LOG_LEVEL=DEBUG
python ui.py
```

### **API Health Check**
The UI includes an API health check feature accessible from the navigation menu to verify connectivity.

## Production Deployment

For production deployment:

1. **Use environment variables for configuration**
2. **Set proper session secret**: Update `SessionMiddleware` secret
3. **Enable HTTPS**: Use reverse proxy (nginx, traefik)
4. **Resource limits**: Configure uvicorn workers and memory limits
5. **Monitoring**: Add logging and health checks

Example production command:
```bash
uvicorn ui:app --host 0.0.0.0 --port 8080 --workers 4
```

## Support

This web UI provides the complete functionality of your CLI system in a modern, user-friendly interface. It maintains all the robust features like bulk knowledge graph ingestion, multi-search capabilities, and secure multi-tenant isolation while adding the convenience of a web interface.

For issues or feature requests, refer to the main project documentation or contact your system administrator.
