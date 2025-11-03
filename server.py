# server.py
from fastapi import FastAPI
from pydantic import BaseModel
from agent.graph import build_graph

app = FastAPI(title="Superstition Stock Agent API")
graph_app = build_graph()

class FortuneRequest(BaseModel):
    user_message: str
    birthdate: str | None = None
    birthtime: str | None = None
    gender: str | None = None
    market: str | None = None
    personal_query: str | None = None

@app.post("/fortune")
def run_superstition_agent(req: FortuneRequest):
    """
    운세/타로 기반 주식 리포트 생성 API
    """
    init_state = {
        "user_message": req.user_message,
        "birthdate": req.birthdate,
        "birthtime": req.birthtime,
        "gender": req.gender,
        "market": req.market,
        "personal_query": req.personal_query,
    }

    out = graph_app.invoke(init_state, {"configurable": {"thread_id": "http"}})

    return {
        "draft_report": out.get("report_markdown"),
        "raw_state": out,
        "needs_postprocess": True,
    }

@app.get("/")
def root():
    return {"status": "ok", "message": "Superstition Stock Agent API"}

