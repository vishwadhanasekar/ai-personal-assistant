
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
import os

app = FastAPI(
    title="AI Personal Assistant",
    description="Intelligent personal AI assistant",
    version="1.0.0"
)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return {
        "name": "AI Personal Assistant",
        "status": "Online",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are an intelligent, friendly "
                                "and helpful personal AI assistant."
                            )
                        },
                        {
                            "role": "user",
                            "content": request.message
                        }
                    ],
                    "stream": False
                }
            )

            response.raise_for_status()
            data = response.json()

            return {
                "reply": data["message"]["content"]
            }

    except httpx.HTTPError:
        raise HTTPException(
            status_code=503,
            detail="AI model is unavailable. Check Ollama."
        )
