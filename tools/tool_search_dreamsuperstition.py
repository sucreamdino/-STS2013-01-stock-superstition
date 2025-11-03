import os
import sqlite3
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

DIR_BASE = Path(__file__).resolve().parent.parent
DIR_DB = DIR_BASE / "Database" / "Personal"
DIR_EMB = DIR_BASE / "Database" / "Embeddings"
DIR_EMB.mkdir(parents=True, exist_ok=True)

env_path = DIR_BASE / "project.env"
if env_path.exists():
    load_dotenv(env_path)

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not found in project.env")

client = OpenAI(api_key=api_key)

def init_embeddings(model: str = "text-embedding-3-small"):
    dream_db = DIR_DB / "dream.db"
    superstition_db = DIR_DB / "superstition.db"

    dream_texts, dream_ids = [], []
    super_texts, super_ids = [], []

    if dream_db.exists():
        conn = sqlite3.connect(dream_db)
        cur = conn.execute("SELECT id, dream_key FROM dream WHERE dream_key IS NOT NULL")
        for id_, key in cur.fetchall():
            dream_texts.append(key.strip())
            dream_ids.append(id_)
        conn.close()
    else:
        print("dream.db not found")

    if superstition_db.exists():
        conn = sqlite3.connect(superstition_db)
        cur = conn.execute("SELECT id, superstition_key FROM superstition WHERE superstition_key IS NOT NULL")
        for id_, key in cur.fetchall():
            super_texts.append(key.strip())
            super_ids.append(id_)
        conn.close()
    else:
        print("superstition.db not found")

    if dream_texts:
        d_resp = client.embeddings.create(model=model, input=dream_texts).data
        dream_vecs = np.array([d.embedding for d in d_resp])
        np.save(DIR_EMB / "dream_vectors.npy", dream_vecs)
        np.save(DIR_EMB / "dream_ids.npy", np.array(dream_ids))
    else:
        np.save(DIR_EMB / "dream_vectors.npy", np.zeros((0, 1536)))
        np.save(DIR_EMB / "dream_ids.npy", np.zeros((0,)))

    if super_texts:
        s_resp = client.embeddings.create(model=model, input=super_texts).data
        super_vecs = np.array([s.embedding for s in s_resp])
        np.save(DIR_EMB / "super_vectors.npy", super_vecs)
        np.save(DIR_EMB / "super_ids.npy", np.array(super_ids))
    else:
        np.save(DIR_EMB / "super_vectors.npy", np.zeros((0, 1536)))
        np.save(DIR_EMB / "super_ids.npy", np.zeros((0,)))

    print("✅ Embedding Complete")

def search_semantic(q: str, topk: int = 5, min_sim: float = 0.10):
    # 쿼리 임베딩 생성
    q_resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=[q],
    ).data[0].embedding
    q_vec = np.array(q_resp).reshape(1, -1)

    # 저장된 벡터 로드
    dream_vecs_path = DIR_EMB / "dream_vectors.npy"
    dream_ids_path = DIR_EMB / "dream_ids.npy"
    super_vecs_path = DIR_EMB / "super_vectors.npy"
    super_ids_path = DIR_EMB / "super_ids.npy"

    dream_vecs = np.load(dream_vecs_path) if dream_vecs_path.exists() else np.zeros((0, 1536))
    dream_ids = np.load(dream_ids_path) if dream_ids_path.exists() else np.array([])
    super_vecs = np.load(super_vecs_path) if super_vecs_path.exists() else np.zeros((0, 1536))
    super_ids = np.load(super_ids_path) if super_ids_path.exists() else np.array([])

    # 데이터베이스 연결
    dream_db = DIR_DB / "dream.db"
    conn_dream = sqlite3.connect(dream_db) if dream_db.exists() else None

    results = []

    # ---- dream ----
    if dream_vecs.size > 0 and conn_dream:
        d_sim = cosine_similarity(q_vec, dream_vecs)[0]
        d_order = np.argsort(d_sim)[::-1]
        for idx in d_order[:topk]:
            score = float(d_sim[idx])
            if score < min_sim:
                continue
            id_ = int(dream_ids[idx])
            row = conn_dream.execute(
                "SELECT dream_key, dream_interpretation, dream_financial_meaning FROM dream WHERE id = ?",
                (id_,),
            ).fetchone()
            if row:
                results.append(
                    {
                        "source": "dream",
                        "key": row[0],
                        "interpretation": row[1],
                        "financial_meaning": row[2],
                        "score": score,
                    }
                )
        # 👉 아무것도 안 걸렸으면 최고 유사도 1개는 무조건 넣어줌
        if not results and d_order.size > 0:
            best = int(d_order[0])
            id_ = int(dream_ids[best])
            row = conn_dream.execute(
                "SELECT dream_key, dream_interpretation, dream_financial_meaning FROM dream WHERE id = ?",
                (id_,),
            ).fetchone()
            if row:
                results.append(
                    {
                        "source": "dream",
                        "key": row[0],
                        "interpretation": row[1],
                        "financial_meaning": row[2],
                        "score": float(d_sim[best]),
                    }
                )
        conn_dream.close()

    if super_vecs.size > 0:
        s_sim = cosine_similarity(q_vec, super_vecs)[0]
        s_top = np.argsort(s_sim)[::-1][:topk]
        conn = sqlite3.connect(DIR_DB / "superstition.db")
        for idx in s_top:
            if s_sim[idx] < min_sim:
                continue
            id_ = int(super_ids[idx])
            row = conn.execute(
                "SELECT superstition_key, superstition_interpretation, superstition_financial_meaning, superstition_country FROM superstition WHERE id = ?",
                (id_,),
            ).fetchone()
            if row:
                results.append({
                    "source": "superstition",
                    "key": row[0],
                    "interpretation": row[1],
                    "financial_meaning": row[2],
                    "country": row[3],
                    "score": float(s_sim[idx]),
                })
        conn.close()

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:topk]
