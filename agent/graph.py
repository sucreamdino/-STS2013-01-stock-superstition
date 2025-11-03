from __future__ import annotations

import re
import sys
import os
import json
from pathlib import Path
from typing import Any, Dict, List
from typing_extensions import TypedDict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from tools.tool_dailyfortune import today_fortune, get_today_tarot
from tools.tool_search_dreamsuperstition import search_semantic
from tools.tool_match_stock import get_threshold, get_stock

from openai import OpenAI

env_path = ROOT / "project.env"
if env_path.exists():
    load_dotenv(env_path)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 풀 리포트 경로에서만 필수
REQUIRED_CORE_FIELDS = ["birthdate", "gender", "market"]


class FortuneState(TypedDict, total=False):
    # 입력 (절대 덮어쓰지 않음)
    user_message: str
    birthdate: str
    birthtime: str
    gender: str
    zodiac: str
    question: str
    market: str
    personal_query: str  # "돼지 꿈", "동전 줍는 꿈" 등

    # 모드
    mode: str  # "report" | "quick_advice"

    # 신호 캐시(세션 내 재사용)
    last_signals: List[Dict[str, Any]]

    # 중간 산출물
    fortune: Dict[str, Any]
    tarot: Dict[str, Any]
    signal: List[Dict[str, Any]]

    context: Dict[str, Any]
    energy_explanation: str

    # 주식 필터링
    threshold: Dict[str, Any]
    candidate: List[Dict[str, Any]]

    # LLM 판단/출력
    llm_confidence: Dict[str, Any]
    report_markdown: str
    ask_message: str
    missing_fields: List[str]
    force_ask: bool


# ------------------------------ 유틸 ------------------------------
def _json_from_codeblock(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    s = value.strip()
    if "```" in s:
        parts = s.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("{") or p.startswith("["):
                try:
                    return json.loads(p)
                except Exception:
                    continue
    try:
        return json.loads(s)
    except Exception:
        return {}


def _extract_json_block(text: str):
    if not isinstance(text, str):
        return text
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return text
    return text


# ------------------------------ 의도 감지 ------------------------------
def detect_intent_node(state: FortuneState) -> Dict[str, Any]:
    """
    - birthdate == '0000-00-00' 이면 quick_advice
    - 메시지에 간단 요청 키워드 포함 시 quick_advice
    - 그 외 report
    """
    msg = (state.get("user_message") or "").lower()
    bd = (state.get("birthdate") or "").strip()

    if bd == "0000-00-00":
        return {"mode": "quick_advice"}

    triggers = ["조언", "연관", "빨리", "한줄", "한 줄", "간단"]
    return {"mode": "quick_advice" if any(t in msg for t in triggers) else "report"}


# ------------------------------ 노드들 ------------------------------
def check_core_node(state: FortuneState) -> Dict[str, Any]:
    # quick_advice는 검사 스킵
    if state.get("mode") == "quick_advice":
        return {"missing_fields": [], "force_ask": False}
    missing = [f for f in REQUIRED_CORE_FIELDS if not state.get(f)]
    return {"missing_fields": missing, "force_ask": ("market" in missing)}


def llm_ask_more_info_node(state: FortuneState) -> Dict[str, Any]:
    missing = state.get("missing_fields") or []
    user_msg = state.get("user_message") or ""

    field_desc: List[str] = []
    for f in missing:
        if f == "birthdate":
            field_desc.append("생년월일(YYYY-MM-DD)")
        elif f == "gender":
            field_desc.append("성별(남/여)")
        elif f == "market":
            field_desc.append("어느 시장인지 (예: kospi, sp500)")
        else:
            field_desc.append(f)

    schema = {
        "name": "ask_message",
        "schema": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "사용자에게 보여줄 질문 문장. 공손하고 짧게.",
                }
            },
            "required": ["message"],
            "additionalProperties": False,
        },
        "strict": True,
    }

    prompt = f"""
너는 '미신/사주 기반 주식 추천 에이전트'다.

사용자가 이런 말을 했다:
[사용자 원문]
{user_msg}

하지만 아래 정보가 없어서 바로 추천을 못 한다:
{", ".join(field_desc) if field_desc else "없음"}

위 정보만 알려주면 오늘 운세 기반으로 종목을 추천해줄 수 있다고
친절하고 자연스럽게, 한국어로 1~2문장으로 물어봐라.
"""

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_schema", "json_schema": schema},
        temperature=0.3,
    )
    data = json.loads(resp.choices[0].message.content)
    return {"ask_message": data["message"]}


def collect_fortune_node(state: FortuneState) -> Dict[str, Any]:
    f = today_fortune(
        birthdate=state["birthdate"],
        birthtime=state.get("birthtime") or "00:00",
        gender=state["gender"],
        zodiac=state.get("zodiac") or "",
    )
    t = get_today_tarot(spread="horseshoe", question=state.get("question") or "오늘 투자/재물 흐름은?")
    return {"fortune": f, "tarot": t}


def collect_signal_node(state: FortuneState) -> Dict[str, Any]:
    """
    - personal_query가 있으면 검색
    - 없으면 last_signals 재사용
    """
    q = state.get("personal_query")
    if q:
        results = search_semantic(q, topk=2, min_sim=0.1)
        return {"signal": results, "last_signals": results}
    prev = state.get("signal") or state.get("last_signals") or []
    return {"signal": prev, "last_signals": prev}


def llm_confidence_node(state: FortuneState) -> Dict[str, Any]:
    if state.get("force_ask"):
        return {
            "llm_confidence": {
                "confidence": 0.0,
                "decision": "ask_more_info",
                "missing_fields": state.get("missing_fields", []),
                "reason": "시장 정보가 없어서 종목 DB를 선택할 수 없음.",
            }
        }

    fortune = state.get("fortune")
    tarot = state.get("tarot")
    signals = state.get("signal") or []
    birthdate = state.get("birthdate")
    gender = state.get("gender")
    market = state.get("market")

    context_desc = f"""
[사용자 입력]
- 생년월일: {birthdate or "없음"}
- 성별: {gender or "없음"}
- 시장: {market or "없음"}

[사주/명리]
{fortune if fortune else "없음"}

[타로]
{tarot if tarot else "없음"}

[개인 미신/꿈 시그널 개수]
{len(signals)}개
"""

    schema = {
        "name": "confidence_decision",
        "schema": {
            "type": "object",
            "properties": {
                "confidence": {"type": "number"},
                "decision": {
                    "type": "string",
                    "enum": ["proceed", "ask_more_info", "fallback_observe"],
                },
                "missing_fields": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
            },
            "required": ["confidence", "decision", "missing_fields", "reason"],
            "additionalProperties": False,
        },
        "strict": True,
    }

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "사주/타로/미신 정보를 보고 추천 가능 여부를 판단하는 역할이다."},
            {"role": "user", "content": context_desc},
        ],
        response_format={"type": "json_schema", "json_schema": schema},
        temperature=0.1,
    )
    data = json.loads(resp.choices[0].message.content)
    return {"llm_confidence": data}


def merge_context_node(state: FortuneState) -> Dict[str, Any]:
    ctx = {
        "source": "misfortune-agent",
        "fortune": state.get("fortune"),
        "tarot": state.get("tarot"),
        "signal": state.get("signal", []),
    }
    return {"context": ctx}


def energy_analysis_node(state: FortuneState) -> Dict[str, Any]:
    fortune = state.get("fortune") or {}
    tarot = state.get("tarot") or {}

    fortune_raw = fortune.get("raw")
    if isinstance(fortune_raw, str):
        fortune_raw = _extract_json_block(fortune_raw)
    elif not isinstance(fortune_raw, dict):
        fortune_raw = {}

    tarot_raw = tarot.get("raw")
    if isinstance(tarot_raw, str):
        tarot_raw = _extract_json_block(tarot_raw)
    elif not isinstance(tarot_raw, dict):
        tarot_raw = {}

    overall = fortune_raw.get("overall_fortune", "")
    money = fortune_raw.get("money_fortune", "")
    element_hint = fortune_raw.get("element_hint", [])

    cards = tarot_raw.get("cards", [])
    tarot_summary = tarot_raw.get("summary", "")

    lucky_words = set(element_hint)
    unlucky_words = set()
    for c in cards:
        name = c.get("name", "")
        pos = c.get("position", "")
        if pos == "정위치" and name in ["The Sun", "The Empress", "The Emperor", "The Star", "The World"]:
            lucky_words.add(name)
        elif pos == "역위치" or name in ["The Tower", "The Devil", "Death", "The Moon"]:
            unlucky_words.add(f"{name}({pos})")

    schema = {
        "name": "energy_analysis",
        "schema": {
            "type": "object",
            "properties": {
                "energy_explanation": {"type": "string", "description": "길/흉 상세 해설"},
            },
            "required": ["energy_explanation"],
            "additionalProperties": False,
        },
        "strict": True,
    }

    prompt = f"""
너는 사주/타로 기반 주식 추천 전문가다. 길한 기운과 불길한 기운을 분석해라.

[사주/명리]
- 전체운: {overall}
- 금전운: {money}
- 주요 오행 요소: {', '.join(element_hint) if element_hint else '없음'}

[타로 카드]
{json.dumps(cards, ensure_ascii=False, indent=2) if cards else '없음'}

타로 요약: {tarot_summary}

요구사항:
- 길한 기운({', '.join(lucky_words) if lucky_words else '없음'})과 불길한 기운({', '.join(unlucky_words) if unlucky_words else '없음'})을 분리해서 설명
- 오행이 나오면 그 오행과 연관된 산업/상품까지 구체적으로 적기
- 투자에서 피해야 하는 패턴도 적기
"""

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "사주/타로 기반 길한/불길한 기운 분석 전문가"},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_schema", "json_schema": schema},
        temperature=0.7,
    )
    data = json.loads(resp.choices[0].message.content)
    return {"energy_explanation": data["energy_explanation"]}


def stock_filter_node(state: FortuneState) -> Dict[str, Any]:
    """
    1. 코사인(전시장 전체)
    2. 섹터/산업
    3. 코사인(완화)
    4. 베타 대역 랜덤
    + 베타 폭 최대 1.2 강제
    """
    raw_threshold = get_threshold(state.get("context"))

    parsed = _json_from_codeblock(raw_threshold["raw"]) if isinstance(raw_threshold, dict) and "raw" in raw_threshold \
        else (raw_threshold if isinstance(raw_threshold, dict) else {})

    # 시장 정규화
    market = (state.get("market") or "kospi").strip().lower()
    if market in ("코스피", "kospi200", "코스피200"):
        market = "kospi"
    elif market in ("s&p500", "s&p", "spx"):
        market = "sp500"

    # 키워드
    base_keywords = parsed.get("keywords") or []

    # 베타 빡빡 세팅
    beta_min = parsed.get("beta_min")
    beta_max = parsed.get("beta_max")
    if beta_min is None and beta_max is None:
        beta_min, beta_max = 0.9, 1.2
    elif beta_min is None and beta_max is not None:
        beta_min = max(0.0, beta_max - 0.6)
    elif beta_min is not None and beta_max is None:
        beta_max = beta_min + 0.6
    if (beta_max - beta_min) > 1.2:
        center = (beta_min + beta_max) / 2
        beta_min = max(0.0, center - 0.6)
        beta_max = center + 0.6
    parsed["beta_min"] = float(beta_min)
    parsed["beta_max"] = float(beta_max)

    # 1) 전시장 코사인
    t1 = {
        "keywords": base_keywords,
        "beta_min": parsed["beta_min"],
        "beta_max": parsed["beta_max"],
        "sim_threshold": parsed.get("sim_threshold", 0.22),
    }
    stocks = get_stock(t1, market=market, topk=5)

    # 2) 섹터/산업
    if not stocks and (parsed.get("sectors") or parsed.get("industries")):
        stocks = get_stock({**parsed}, market=market, topk=5)

    # 3) 코사인 완화
    if not stocks and (parsed.get("sectors") or parsed.get("industries")):
        stocks = get_stock({**parsed, "sim_threshold": 0.05}, market=market, topk=5)

    # 4) 베타 랜덤
    if not stocks:
        stocks = get_stock({"keywords": [], "beta_min": parsed["beta_min"], "beta_max": parsed["beta_max"]},
                           market=market, topk=5)

    return {"threshold": parsed, "candidate": stocks or []}


def report_node(state: FortuneState) -> Dict[str, Any]:
    fortune = state.get("fortune") or {}
    tarot = state.get("tarot") or {}
    candidates = state.get("candidate") or []
    signals = state.get("signal") or []

    fortune_raw = fortune.get("raw")
    if isinstance(fortune_raw, str):
        fortune_raw = _extract_json_block(fortune_raw)
    elif not isinstance(fortune_raw, dict):
        fortune_raw = {}

    tarot_raw = tarot.get("raw")
    if isinstance(tarot_raw, str):
        tarot_raw = _extract_json_block(tarot_raw)
    elif not isinstance(tarot_raw, dict):
        tarot_raw = {}

    overall = fortune_raw.get("overall_fortune", "")
    money = fortune_raw.get("money_fortune", "")
    element_hint = fortune_raw.get("element_hint", [])

    cards = tarot_raw.get("cards", [])
    tarot_summary = tarot_raw.get("summary", "")

    lucky_words = set(element_hint)
    unlucky_words = set()
    for c in cards:
        name = c.get("name", "")
        pos = c.get("position", "")
        if pos == "정위치" and name in ["The Sun", "The Empress", "The Emperor", "The Star", "The World"]:
            lucky_words.add(name)
        elif pos == "역위치" or name in ["The Tower", "The Devil", "Death", "The Moon"]:
            unlucky_words.add(f"{name}({pos})")

    existing_energy = state.get("energy_explanation")

    schema = {
        "name": "detailed_report",
        "schema": {
            "type": "object",
            "properties": {
                "saju_summary": {"type": "string"},
                "tarot_cards": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "slot": {"type": "string"},
                            "name": {"type": "string"},
                            "position": {"type": "string"},
                            "detailed_interpretation": {"type": "string"},
                        },
                        "required": ["slot", "name", "position", "detailed_interpretation"],
                        "additionalProperties": False,
                    },
                },
                "tarot_overall_summary": {"type": "string"},
                "energy_explanation": {"type": "string"},
                "final_advice": {"type": "string"},
            },
            "required": ["saju_summary", "tarot_cards", "tarot_overall_summary", "energy_explanation", "final_advice"],
            "additionalProperties": False,
        },
        "strict": True,
    }

    # 꿈/미신 강제 포함 텍스트
    if signals:
        signal_lines = []
        for s in signals:
            source = s.get("source", "")
            key = s.get("key", "")
            interp = s.get("interpretation", "")
            fin = s.get("financial_meaning", "")
            score = s.get("score")
            line = f"- [{source}] {key} → {interp} / 재물의미: {fin}"
            if score is not None:
                line += f" (sim={score:.3f})"
            signal_lines.append(line)
        signal_text = "\n".join(signal_lines)
    else:
        signal_text = "없음"

    if existing_energy:
        prompt = f"""
너는 사주/타로 기반 주식 추천 리포트를 작성하는 전문가다.

[사주/명리]
- 전체운: {overall}
- 금전운: {money}
- 오행: {', '.join(element_hint) if element_hint else '없음'}

[타로 카드]
{json.dumps(cards, ensure_ascii=False, indent=2) if cards else '없음'}

타로 요약: {tarot_summary}

[개인 꿈/미신 시그널]
{signal_text}

요구사항:
1. saju_summary: 오행까지 포함한 요약
2. tarot_cards: 카드별로 2~3문장
3. tarot_overall_summary: 3~4문장
4. energy_explanation: 아래 내용을 그대로 사용
{existing_energy}
5. final_advice: 꿈/미신 시그널이 있다면 반드시 한 문단 이상으로 풀어 써라.
"""
    else:
        prompt = f"""
너는 사주/타로 기반 주식 추천 리포트를 작성하는 전문가다.

[사주/명리]
- 전체운: {overall}
- 금전운: {money}
- 오행: {', '.join(element_hint) if element_hint else '없음'}

[타로 카드]
{json.dumps(cards, ensure_ascii=False, indent=2) if cards else '없음'}

타로 요약: {tarot_summary}

[개인 꿈/미신 시그널]
{signal_text}

요구사항:
1. saju_summary: 오행의 투자 연결까지
2. tarot_cards: 카드별로 2~3문장
3. tarot_overall_summary: 3~4문장
4. energy_explanation: 길한 기운({', '.join(lucky_words) if lucky_words else '없음'})과 불길한 기운({', '.join(unlucky_words) if unlucky_words else '없음'})을 분리해서 설명
5. final_advice: 꿈/미신 시그널이 있다면 반드시 그 해석과 "그래서 오늘은 어떤 스타일 종목이 어울리는지"까지 연결
"""

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "상세하고 친근한 주식 투자 조언 리포트를 작성하는 역할이다."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_schema", "json_schema": schema},
        temperature=0.7,
    )
    detailed = json.loads(resp.choices[0].message.content)

    parts: List[str] = []
    parts.append("**1) 오늘의 사주 요약**")
    parts.append(detailed["saju_summary"])
    parts.append("")

    parts.append("**2) 타로 카드 해석**")
    if detailed.get("tarot_cards"):
        for c in detailed["tarot_cards"]:
            parts.append(f"- {c.get('slot','')}: {c.get('name','')} ({c.get('position','')})")
            parts.append(f"  {c.get('detailed_interpretation','')}")
            parts.append("")
    else:
        parts.append("- 카드 데이터가 비어 있습니다.\n")
    parts.append(f"**타로 전체 요약**\n{detailed['tarot_overall_summary']}")
    parts.append("")

    parts.append("**3) 길한 기운 vs 불길한 기운**")
    parts.append(detailed["energy_explanation"])
    parts.append("")

    parts.append("**4) 개인 신호 (꿈/미신)**")
    if signals:
        parts.append("이 섹션은 사용자가 언급한 꿈/미신 정보를 바탕으로 자동으로 생성되었습니다.\n")
        for s in signals:
            source_type = s.get("source", "")
            key = s.get("key", "")
            interpretation = s.get("interpretation", "")
            financial = s.get("financial_meaning", "")
            if source_type == "dream":
                parts.append(f"- 🌙 꿈: **{key}**")
                parts.append(f"  - 해석: {interpretation}")
                parts.append(f"  - 재물/투자 의미: {financial}")
            else:
                country = s.get("country", "")
                parts.append(f"- ⭐ 미신: **{key}** ({country})")
                parts.append(f"  - 해석: {interpretation}")
                parts.append(f"  - 재물/투자 의미: {financial}")
        parts.append("")
    else:
        parts.append("- (오늘은 꿈/미신 입력이 없어서 이 섹션은 비어 있습니다.)\n")

    parts.append("**5) 추천 종목 리스트**")
    if candidates:
        for st in candidates[:5]:
            parts.append(
                f"- {st['name']} ({st['symbol']}) | β={st.get('beta')} | 5D={st.get('return_5d')} | 섹터={st.get('sector')}\n"
                f"  📈 {st.get('summary','')}"
            )
    else:
        parts.append("- 오늘은 관망이 유리합니다. '목'·'불' 관련 섹터만 뉴스 체크하세요.")
    parts.append("")

    parts.append("**6) 오늘의 종합 조언**")
    parts.append(detailed["final_advice"])

    return {"report_markdown": "\n".join(parts)}


def quick_advice_node(state: FortuneState) -> Dict[str, Any]:
    """
    birthdate == '0000-00-00' 또는 간단 요청 시,
    꿈/미신 신호만으로 빠른 조언을 생성.
    """
    signals = state.get("signal") or []
    if not signals:
        return {
            "report_markdown": (
                "**빠른 조언**\n"
                "- 최근 꿈/미신 신호를 찾지 못했어요. 예: '돼지 꿈' 같이 키워드를 알려주시면 연결해서 바로 조언 드릴게요."
            )
        }

    bullets = []
    for s in signals[:3]:
        k = s.get("key", "")
        interp = s.get("interpretation", "")
        fin = s.get("financial_meaning", "")
        bullets.append(f"- **{k}**: {interp} → **투자 의미**: {fin}")

    return {
        "report_markdown": (
            "**빠른 조언**\n" + "\n".join(bullets) +
            "\n\n- 위 테마/연관 섹터 위주로 뉴스 체크/관망을 권합니다. (시장 주시면 종목도 바로 뽑아드려요)"
        )
    }


def report_observe_node(state: FortuneState) -> Dict[str, Any]:
    fortune = state.get("fortune")
    tarot = state.get("tarot")

    prompt = f"""
너는 오늘의 사주/명리와 타로카드 점을 기반으로 리포트를 작성한다.

[사주/명리]
{fortune}

[타로]
{tarot}

요구사항:
1. 관망이라면 왜 관망인지,
2. 관망이라면 대신 어떤 신호를 기다려야 하는지,
3. 불길한 키워드가 있으면 무엇인지,
4. 마지막 한 줄 조언을 써라.
"""
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
    )
    return {"report_markdown": resp.choices[0].message.content}


# ------------------------------ 라우터/그래프 ------------------------------
def core_router(state: FortuneState) -> str:
    missing = state.get("missing_fields") or []
    return "ask_more_info" if missing else "collect_fortune"


def confidence_router(state: FortuneState) -> str:
    return state["llm_confidence"]["decision"]


def build_graph():
    workflow = StateGraph(FortuneState)

    workflow.add_node("detect_intent", detect_intent_node)
    workflow.add_node("check_core", check_core_node)
    workflow.add_node("ask_more_info", llm_ask_more_info_node)
    workflow.add_node("collect_fortune", collect_fortune_node)
    workflow.add_node("collect_signal", collect_signal_node)
    workflow.add_node("llm_confidence", llm_confidence_node)
    workflow.add_node("merge_context", merge_context_node)
    workflow.add_node("energy_analysis", energy_analysis_node)
    workflow.add_node("stock_filter", stock_filter_node)
    workflow.add_node("report", report_node)
    workflow.add_node("report_observe", report_observe_node)
    workflow.add_node("quick_advice", quick_advice_node)

    workflow.set_entry_point("detect_intent")

    # detect_intent → 모드 분기
    workflow.add_conditional_edges(
        "detect_intent",
        lambda st: st.get("mode", "report"),
        {
            "quick_advice": "collect_signal",
            "report": "check_core",
        },
    )

    # 빠른조언 경로
    workflow.add_edge("collect_signal", "quick_advice")
    workflow.add_edge("quick_advice", END)

    # 풀 리포트 경로
    workflow.add_conditional_edges(
        "check_core",
        core_router,
        {"ask_more_info": "ask_more_info", "collect_fortune": "collect_fortune"},
    )
    workflow.add_edge("collect_fortune", "collect_signal")
    workflow.add_edge("collect_signal", "llm_confidence")
    workflow.add_conditional_edges(
        "llm_confidence",
        confidence_router,
        {"proceed": "merge_context", "ask_more_info": "ask_more_info", "fallback_observe": "report_observe"},
    )
    workflow.add_edge("merge_context", "energy_analysis")
    workflow.add_edge("energy_analysis", "stock_filter")
    workflow.add_edge("stock_filter", "report")
    workflow.add_edge("ask_more_info", END)
    workflow.add_edge("report_observe", END)
    workflow.add_edge("report", END)

    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    return app


if __name__ == "__main__":
    from pprint import pprint

    app = build_graph()

    # 예시: 풀 리포트
    init_state: FortuneState = {
        "user_message": "오늘 검은 고양이 꿈 꿨어. 뭐 사?",
        "birthdate": "2002-09-21",
        "gender": "male",
        "market": "sp500",
        "personal_query": "검은 고양이 꿈",
    }

    # 빠른 조언 모드 예시:
    # init_state["birthdate"] = "0000-00-00"

    config = {"configurable": {"thread_id": "test_session_1"}}
    out = app.invoke(init_state, config)

    pprint(out)
    print("\n===== REPORT =====")
    print(out.get("report_markdown") or out.get("ask_message"))
