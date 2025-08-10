# uvicorn main:app --reload --port 8001

from fastapi import FastAPI, HTTPException, Query
from agent import get_agent
from pydantic import BaseModel
import json
from agent import user_agents
import os
from embedding import embed_docs
from utils.log import logger
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Add this middleware before any routes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or specify allowed origins like ["https://example.com"]
    allow_credentials=True,
    allow_methods=["*"],  # or specify methods like ["GET", "POST"]
    allow_headers=["*"],  # or specify allowed headers
)

class QueryRequest(BaseModel):
    question: str

@app.get("/ping")
async def root():
    return {"message": "ReAct Agent is up and running!"}

@app.get("/agents-list")
async def agents_list():
    return {"active_user_ids": list(user_agents.keys())}

@app.post("/ask")
async def ask_question(payload: QueryRequest, user_id: str = Query(...)):
    if not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required")

    if not os.path.exists(user_id):
        # If missing, generate basic workspace for user before proceeding
        embed_docs(user_id)
        logger.info(f"Workspace creation completed for user: {user_id}")

    agent = get_agent(user_id)

    base_question = payload.question
    max_retries = 2

    for attempt in range(max_retries):
        # Modify question only for retries
        question = base_question
        if attempt > 0:
            question += " (get info by looking up on sources)"

        response = agent.run(question)

        try:
            response_json = json.loads(response)

            # If info is not obtained via tool calling, retry
            if not response_json.get("origin"):
                if attempt < max_retries - 1:
                    continue
                else:
                    return {
                        "answer": "There was an error while getting info, please try again.",
                        "sources": [],
                        "question": base_question
                    }

            # Add original question to response
            response_json["question"] = base_question
            return response_json

        except json.JSONDecodeError:
            if attempt < max_retries - 1:
                continue
            return {
                "answer": "There was an error while parsing info, please try again.",
                "sources": [],
                "question": base_question
            }

    return {
        "answer": "Failed to get a valid response.",
        "sources": [],
        "question": base_question
    }