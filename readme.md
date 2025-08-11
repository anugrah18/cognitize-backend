# ReAct Agent Backend with FastAPI and LangChain

This project provides a backend service implementing a ReAct-style conversational AI agent powered by LangChain and OpenAI. The backend exposes REST endpoints to interact with the agent, supporting multiple user workspaces, memory, and tool integrations.

---

## Features

- **ReAct-style Agent:** Uses LangChain's conversational agent with tool-based reasoning.
- **Multi-tool support:** Search, summarize, metadata update, YouTube video lookup, motivation, dictionary lookup, and more.
- **Conversation memory:** Maintains context with `ConversationSummaryBufferMemory`.
- **User-specific workspaces:** Separate workspace and embeddings per user.
- **FastAPI backend:** REST API with CORS enabled.
- **Langsmith tracing:** Optional tracing integration for debugging and analytics.

---

## Requirements

- Python 3.9 or higher
- [OpenAI API Key](https://platform.openai.com/account/api-keys)
- (Optional) Langsmith API Key for tracing

---

## Installation

1. Clone the repository

```bash
git clone https://github.com/anugrah18/cognitize-backend.git
cd cognitize-backend
```

2. Create and activate a virtual environment (optional but recommended)
```python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
```

3. Install dependencies
```
pip install -r requirements.txt
```

4. Create a .env file in the project root with your API keys
```
EMBEDDING_MODEL = text-embedding-ada-002
OPENAI_API_KEY=your_openai_api_key_here
LANGCHAIN_API_KEY=your_langsmith_api_key_here   # Optional
LANGCHAIN_PROJECT=StudyGuideAgent               # Optional
LANGCHAIN_TRACING_V2=true                        # Optional
```

## Running the Server
```bash
uvicorn main:app --reload --port 8001
```

## API Endpoints

### 1. Health Check

**GET** `/ping`

- Returns a simple message to confirm the server is running.

**Example:**

```bash
curl -X GET http://localhost:8001/ping
```

### 2. Ask the Agent
**POST** `/ask?user_id={user_id}`

(*Note*: user_id is **required** field)

Request Body JSON is as follows:

{
  "question": "Your question here"
}

```bash
curl -X POST "http://localhost:8001/ask?user_id=testuser" \
     -H "Content-Type: application/json" \
     -d '{"question": "Whats the definition of computer?"}'
```

## Workspace Initialization
On first request with a new user_id, a workspace is automatically initialized by embedding documents. Ensure the application has write permissions in the workspace directory.