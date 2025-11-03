# mcp_server.py
import asyncio
import json
from typing import Any, Dict

from mcp.server.fastmcp import FastMCP
from agent.graph import build_graph

app = FastMCP("superstition_stock_agent")
graph_app = build_graph()

@app.tool()
def run_superstition_agent(
    user_message: str,
    birthdate: str | None = None,
    birthtime: str | None = None,
    gender: str | None = None,
    market: str | None = None,
    personal_query: str | None = None,
) -> Dict[str, Any]:
    """
    운세/타로/미신 기반 주식 리포트 생성기.
    LangGraph 그래프를 실행하여 초안을 생성한다.
    """
    init_state = {
        "user_message": user_message,
        "birthdate": birthdate,
        "birthtime": birthtime,
        "gender": gender,
        "market": market,
        "personal_query": personal_query,
    }
    out = graph_app.invoke(init_state, {"configurable": {"thread_id": "mcp"}})

    return {
        "draft_report": out.get("report_markdown"),
        "raw_state": out,
        "needs_postprocess": True,
    }

if __name__ == "__main__":
    asyncio.run(app.run())
