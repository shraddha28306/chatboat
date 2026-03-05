# Combat Solutions AI Chatbot

A full-stack AI chatbot built with **Python (FastAPI)** backend, **HTML/CSS/JS** frontend, powered by **Google Gemini (gemini-1.5-flash)** via LangGraph.

## Project Structure

```
combat-chatbot/
├── backend/
│   ├── __init__.py           # Makes backend a Python package
│   ├── main.py               # FastAPI server (all API routes)
│   ├── chatbot.py            # LangGraph chatbot with memory  (Task 3)
│   ├── dag_router.py         # DAG routing - calc vs LLM      (Task 5)
│   ├── monitor.py            # MLOps latency monitoring       (Task 1)
│   ├── langchain_pipeline.py # LangChain pipeline demo        (Task 2)
│   └── prompt_engineering.py # Prompt comparison              (Task 6)
├── frontend/
│   └── index.html            # Full web UI (HTML/CSS/JS)
├── .env.example              # API key template
├── .gitignore
├── Dockerfile                # Docker setup                   (Task 4)
├── requirements.txt
└── README.md                 # This file                      (Task 7)
```

## Setup

### 1. Install dependencies
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

### 2. Get your FREE Google API Key
1. Go to https://aistudio.google.com/app/apikey
2. Sign in with Google account
3. Click "Create API Key"
4. Copy the key (starts with AIza...)

### 3. Add your key to .env
```bash
# Rename .env.example to .env
# Open .env and set:
GOOGLE_API_KEY=AIza-your-key-here
```

### 4. Run the server
```bash
uvicorn backend.main:app --reload --port 8000
```

### 5. Open in browser
```
http://localhost:8000
```

## Running with Docker

```bash
docker build -t combat-chatbot .

docker run -p 8000:8000 -e GOOGLE_API_KEY=AIza-your-key-here combat-chatbot
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web UI |
| POST | `/api/chat` | Chat with memory + routing |
| POST | `/api/monitor` | Test latency and tokens |
| GET | `/api/health` | Health check |
| GET | `/docs` | Swagger API docs |

## Example Input/Output

```
User: Hi! My name is Alex.
Bot:  Hello Alex! Nice to meet you!

User: Calculate 25 + 37
Bot:  Result: 62        [routed to Calculator]

User: What is LangGraph?
Bot:  LangGraph is...   [routed to LLM]

User: What is my name?
Bot:  Your name is Alex! [memory working]
```

## Tasks Checklist

- [x] Task 1: MLOps monitoring (latency, tokens)
- [x] Task 2: LangChain pipeline (PromptTemplate + Memory)
- [x] Task 3: Chatbot with memory (LangGraph 4-node flow)
- [x] Task 4: Docker (Dockerfile + build + run)
- [x] Task 5: DAG routing (Calculator vs LLM)
- [x] Task 6: Prompt engineering (3 variations)
- [x] Task 7: Documentation (README)
