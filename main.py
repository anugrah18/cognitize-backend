# uvicorn main:app --reload --port 8000

from fastapi import FastAPI
from agent import get_agent

app = FastAPI()

@app.get("/ping")
async def root():
    return {"message": "ReAct Agent is up and running!"}


# TODO : ADD API CALL TO ASK AGENTS
