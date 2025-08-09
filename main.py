# uvicorn main:app --reload --port 8000

from fastapi import FastAPI

app = FastAPI()

@app.get("/ping")
async def root():
    return {"message": "ReAct Agent is up and running!"}



