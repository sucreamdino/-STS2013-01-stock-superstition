from __future__ import annotations

import os
import json
import sqlite3
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

DIR_BASE = Path(__file__).resolve().parent.parent
DIR_DB_FINANCE = DIR_BASE / "Database" / "Finance"

env_path = DIR_BASE / "project.env"
if env_path.exists():
    load_dotenv(env_path)


def _get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found in project.env")
    return OpenAI(api_key=api_key)


def _ask_json(prompt: str, model: str = "gpt-4o") -> dict:
    client = _get_client()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "너는 투자 필터 파라미터를 JSON으로만 출력하는 도우미다. 마크다운 금지, 설명 금지, 한국어 문장 금지. JSON만 내보내.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    text = resp.choices[0].message.content.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}


def get_threshold(context: dict, model: str = "gpt-4o") -> dict:
    prompt = f"""
아래는 오늘 운세/사주/타로/꿈/미신으로부터 모은 컨텍스트다.
이걸 보고 오늘 추천할 '주식 필터'를 만들어라.

컨텍스트:
{json.dumps(context, ensure_ascii=False, indent=2)}

JSON 형식:
{{
  "sectors": ["Technology", "Financial", ...],
  "industries": ["Semiconductors", ...],
  "beta_min": 0.7,
  "beta_max": 1.5,
  "return_5d_min": -0.05,
  "return_60d_min": -0.1,
  "keywords": ["AI", "memory", "display"],
  "description": "왜 이런 필터가 나왔는지 설명"
}}

규칙:
1. sectors/industries는 없으면 [].
2. keywords는 3~7개 사이.
3. 공격적인 운세면 beta_max 를 1.8 이상으로, 보수적이면 1.2 이하로.
4. 반드시 위 JSON만 출력.
"""
    out = _ask_json(prompt, model=model)
    return out


def get_db_path(market: str) -> Path:
    if market == "sp500":
        return DIR_DB_FINANCE / "sp500.db"
    elif market == "kospi":
        return DIR_DB_FINANCE / "kospi200.db"
    else:
        raise ValueError(f"Unknown market: {market}")


def _load_rows(market: str, sectors: list[str], industries: list[str]):
    db_path = get_db_path(market)
    conn = sqlite3.connect(db_path)
    q = """
        SELECT symbol, shortname, sector, industry, summary,
               market_cap_rank, return_5d, return_60d, beta
        FROM stock_master WHERE 1=1
    """
    params = []
    if sectors:
        q += " AND sector IN ({})".format(",".join(["?"] * len(sectors)))
        params.extend(sectors)
    if industries:
        q += " AND industry IN ({})".format(",".join(["?"] * len(industries)))
        params.extend(industries)
    rows = conn.execute(q, params).fetchall()
    conn.close()
    return rows


def _cosine_rank(rows, keywords: list[str], client: OpenAI, sim_threshold: float, topk: int):
    if not rows or not keywords:
        return []
    query_text = " ".join(keywords)
    q_emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=[query_text],
    ).data[0].embedding
    q_vec = np.array(q_emb).reshape(1, -1)

    summaries = []
    for r in rows:
        sym, name, sec, ind, summ, *_ = r
        text = " ".join([x for x in [name, sec, ind, summ] if x])
        summaries.append(text)

    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=summaries,
    )
    stock_vecs = np.array([d.embedding for d in resp.data])
    sims = cosine_similarity(q_vec, stock_vecs)[0]

    scored = []
    for i, r in enumerate(rows):
        sym, name, sec, ind, summ, mcap, r5, r60, beta = r
        sim = float(sims[i])
        if sim < sim_threshold:
            continue
        scored.append(
            {
                "symbol": sym,
                "name": name,
                "sector": sec,
                "industry": ind,
                "summary": summ,
                "beta": beta,
                "return_5d": r5,
                "return_60d": r60,
                "similarity": sim,
            }
        )

    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:topk]


def get_stock(threshold: dict, market: str = "kospi", topk: int = 10):
    client = _get_client()

    sectors = threshold.get("sectors") or []
    industries = threshold.get("industries") or []
    beta_min = threshold.get("beta_min")
    beta_max = threshold.get("beta_max")
    ret5_min = threshold.get("return_5d_min")
    ret60_min = threshold.get("return_60d_min")
    keywords = threshold.get("keywords") or []
    sim_threshold = threshold.get("sim_threshold", 0.35)

    rows = _load_rows(market, sectors, industries)

    stage1 = _cosine_rank(rows, keywords, client, sim_threshold, topk)
    if stage1:
        return stage1

    loose_rows = rows
    if not rows:
        loose_rows = _load_rows(market, [], [])

    stage2 = []
    for r in loose_rows:
        sym, name, sec, ind, summ, mcap, r5, r60, beta = r
        ok_beta = (
            beta is not None
            and beta_min is not None
            and beta_max is not None
            and beta_min <= beta <= beta_max
        )
        ok_return = (
            (r5 is not None and ret5_min is not None and r5 >= ret5_min)
            or (r60 is not None and ret60_min is not None and r60 >= ret60_min)
        )
        if ok_beta or ok_return:
            stage2.append(
                {
                    "symbol": sym,
                    "name": name,
                    "sector": sec,
                    "industry": ind,
                    "summary": summ,
                    "beta": beta,
                    "return_5d": r5,
                    "return_60d": r60,
                    "similarity": 0.0,
                }
            )
    if stage2:
        stage2.sort(key=lambda x: (x["beta"] is not None, x["beta"]), reverse=True)
        return stage2[:topk]

    energy_like = False
    trigger_words = ["에너지", "친환경", "자원", "목", "나무", "원자재", "화학", "배터리"]
    ctx_text = json.dumps(threshold, ensure_ascii=False)
    for t in trigger_words:
        if t in ctx_text:
            energy_like = True
            break

    if energy_like:
        fallback_rows = _load_rows(market, [], [])
        fallback = []
        for r in fallback_rows:
            sym, name, sec, ind, summ, mcap, r5, r60, beta = r
            if sec and any(x in sec for x in ["에너지", "화학", "전기", "운수", "철강"]):
                if beta is not None and beta >= 1.0:
                    fallback.append(
                        {
                            "symbol": sym,
                            "name": name,
                            "sector": sec,
                            "industry": ind,
                            "summary": summ,
                            "beta": beta,
                            "return_5d": r5,
                            "return_60d": r60,
                            "similarity": 0.0,
                        }
                    )
        if fallback:
            fallback.sort(key=lambda x: x["beta"] if x["beta"] is not None else 0, reverse=True)
            return fallback[:topk]

    return []
