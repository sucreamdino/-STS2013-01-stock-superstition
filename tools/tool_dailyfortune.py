# tools/tool_dailyfortune.py

from __future__ import annotations

import os
import json
from pathlib import Path
from datetime import date

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / "project.env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

TODAY = date.today().isoformat()


def _get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found in project.env")
    return OpenAI(api_key=api_key)


def _force_json_with_chat(prompt: str, model: str = "gpt-4o") -> dict:
    client = _get_client()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "너는 반드시 JSON만 출력한다. 마크다운, 설명, 한국어 문장 넣지 마라. 키는 내가 요구한 것만 둔다.",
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


def today_fortune(
    birthdate: str,
    birthtime: str,
    gender: str,
    zodiac: str,
):
    prompt = f"""
아래 형식의 JSON 하나만 출력해.

형식:
{{
  "day": "YYYY-MM-DD",
  "overall_fortune": "오늘 하루 전체 운세 요약",
  "money_fortune": "금전/투자/재물 관련 운세",
  "caution": "주의해야 할 점",
  "element_hint": ["수","목","불"]
}}

규칙:
- 오늘 날짜는 {TODAY}
- 하루 운세만.
- money_fortune 는 투자/주식 행동으로 바로 읽을 수 있게 한 줄로.
- element_hint 는 오행/속성/사물 힌트가 보일 때만.

사용자 정보:
- 생년월일: {birthdate}
- 태어난 시각: {birthtime or "모름"}
- 성별: {gender}
- 띠: {zodiac or "모름"}
"""
    out = _force_json_with_chat(prompt)

    normalized = {
        "source": "saju",
        "raw": out,
        "normalized": {
            "element_bias": out.get("element_hint") or [],
            "message": out.get("money_fortune", ""),
        },
    }
    return normalized


def get_today_tarot(spread: str = "horseshoe", question: str = "오늘의 투자/재물 흐름은?"):
    today = date.today().isoformat()
    prompt = f"""
아래 형식의 JSON 하나만 출력해.

형식:
{{
  "day": "{today}",
  "spread": "{spread}",
  "cards": [
    {{
      "name": "카드 이름",
      "slot": "현재|과거|미래|조언|결과 중 하나",
      "position": "정위치" ,
      "meaning": "카드의 일반 의미",
      "finance_interpretation": "투자/재물 관점 해석"
    }}
  ],
  "summary": "오늘 전체 타로 요약",
  "money_advice": "buy/add/hold/take_profit/avoid 가 드러나는 문장"
}}

규칙:
- 카드 최소 4장 이상.
- 각 카드마다 slot, position, meaning, finance_interpretation 전부 채워.
- position 은 "정위치" 또는 "역위치" 둘 중 하나만.
- 투자 관점에서 해석을 꼭 넣어.
- JSON 외 다른 텍스트는 절대 넣지 마.
"""
    out = _force_json_with_chat(prompt)
    return out
