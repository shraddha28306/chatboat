"""
Combat Solutions Chatbot - FastAPI Backend
Uses: Google Gemini API
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
import time
import os
from pathlib import Path

from backend.chatbot import run_chatbot
from backend.monitor import monitor_call
from backend.dag_router import run_dag

app = FastAPI(title="Combat Solutions Chatbot API", version="1.0.0")

# Allow frontend to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
frontend_path = Path(__file__).parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


# ── Request / Response Models ──────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    memory: Optional[List[dict]] = []

class ChatResponse(BaseModel):
    response: str
    memory: List[dict]
    latency: float
    route: str

class MonitorRequest(BaseModel):
    prompt: str

class MonitorResponse(BaseModel):
    response: str
    latency_seconds: float
    tokens_used: int


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def serve_frontend():
    """Serve the HTML frontend."""
    return FileResponse(str(frontend_path / "index.html"))


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Main chat endpoint with memory and DAG routing."""
    try:
        start = time.time()
        result = run_dag(req.message, req.memory)
        latency = round(time.time() - start, 2)

        return ChatResponse(
            response=result["output"],
            memory=result["memory"],
            latency=latency,
            route=result["route"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/monitor", response_model=MonitorResponse)
def monitor(req: MonitorRequest):
    """MLOps monitoring endpoint — measures latency and token usage."""
    try:
        result = monitor_call(req.prompt)
        return MonitorResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
def health():
    """Simple health check."""
    return {"status": "ok", "service": "Combat Solutions Chatbot"}


@app.get("/api/stats")
def stats():
    """Basic usage stats."""
    return {
        "total_messages": 0,
        "avg_latency": 0,
        "model": "gemini-1.5-flash",
        "status": "running"
    }
