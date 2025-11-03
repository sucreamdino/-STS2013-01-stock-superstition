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

# 필수로 받아야 하는 항목
REQUIRED_CORE_FIELDS = ["birthdate", "gender", "market"]


class FortuneState(TypedDict, total=False):
    # 입력
    user_message: str
    birthdate: str
    birthtime: str
    gender: str
    zodiac: str
    question: str
    market: str
    personal_query: str  # "돼지 꿈", "동전 줍는 꿈" 이런 거

    # 중간 산출물
    fortune: Dict[str, Any]
    tarot: Dict[str, Any]
    signal: List[Dict[str, Any]]  # 꿈/미신 검색 결과

    context: Dict[str, Any]
    energy_explanation: str

    # 주식 필터링
    threshold: Dict[str, Any]
    candidate: List[Dict[str, Any]]

    # LLM 판단
    llm_confidence: Dict[str, Any]
    report_markdown: str
    ask_message: str
    missing_fields: List[str]
    force_ask: bool


# ---------------------------------------------------------------------------
# 유틸
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 노드들
# ---------------------------------------------------------------------------
def check_core_node(state: FortuneState) -> FortuneState:
    missing = [f for f in REQUIRED_CORE_FIELDS if not state.get(f)]
    state["missing_fields"] = missing
    # 시장 없으면 무조건 물어보게
    state["force_ask"] = "market" in missing
    return state


def llm_ask_more_info_node(state: FortuneState) -> FortuneState:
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

    content = resp.choices[0].message.content
    data = json.loads(content)
    state["ask_message"] = data["message"]
    return state


def collect_fortune_node(state: FortuneState) -> FortuneState:
    birthdate = state["birthdate"]
    gender = state["gender"]
    birthtime = state.get("birthtime") or "00:00"
    zodiac = state.get("zodiac") or ""
    question = state.get("question") or "오늘 투자/재물 흐름은?"

    f = today_fortune(
        birthdate=birthdate,
        birthtime=birthtime,
        gender=gender,
        zodiac=zodiac,
    )
    t = get_today_tarot(spread="horseshoe", question=question)

    state["fortune"] = f
    state["tarot"] = t
    return state


def collect_signal_node(state: FortuneState) -> FortuneState:
    """
    사용자가 '오늘 돼지 꿈 꿨어' 같은 걸 보냈을 때 dream/superstition에서 유사도 탐색
    여기서 무조건 하나는 뽑도록 search_semantic 쪽이 이미 보정돼 있음.
    """
    q = state.get("personal_query")
    if not q:
        state["signal"] = []
        return state

    # 상위 5개 중에서도 유사도가 충분히 높은 것만 반환 (threshold를 높여서 관련성 높은 결과만)
    results = search_semantic(q, topk=5, min_sim=0.35)
    state["signal"] = results
    return state


def llm_confidence_node(state: FortuneState) -> FortuneState:
    if state.get("force_ask"):
        state["llm_confidence"] = {
            "confidence": 0.0,
            "decision": "ask_more_info",
            "missing_fields": state.get("missing_fields", []),
            "reason": "시장 정보가 없어서 종목 DB를 선택할 수 없음.",
        }
        return state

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
                "missing_fields": {
                    "type": "array",
                    "items": {"type": "string"},
                },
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

    content = resp.choices[0].message.content
    data = json.loads(content)
    state["llm_confidence"] = data
    return state


def merge_context_node(state: FortuneState) -> FortuneState:
    ctx = {
        "source": "misfortune-agent",
        "fortune": state.get("fortune"),
        "tarot": state.get("tarot"),
        "signal": state.get("signal", []),
    }
    state["context"] = ctx
    return state


def energy_analysis_node(state: FortuneState) -> FortuneState:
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
                "energy_explanation": {
                    "type": "string",
                    "description": "길한 기운과 불길한 기운에 대한 상세 해설",
                }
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

    content = resp.choices[0].message.content
    data = json.loads(content)
    state["energy_explanation"] = data["energy_explanation"]
    return state


def stock_filter_node(state: FortuneState) -> FortuneState:
    """
    네가 요구한 순서:
    1. 코사인(전시장)  → 키워드만 가지고 전시장 전체에서 비슷한 거 먼저
    2. 섹터/산업      → 운세가 지정해 준 섹터/산업 있으면 그걸로 한 번 더
    3. 코사인(완화)    → 섹터/산업 안에서 유사도 다시 돌리되 임계값 낮춤
    4. 베타 범위 랜덤   → 그래도 없으면 같은 베타 대역에서 랜덤
    """
    ctx = state["context"]
    raw_threshold = get_threshold(ctx)

    # LLM이 {"raw": "..."}로 줄 때
    if isinstance(raw_threshold, dict) and "raw" in raw_threshold:
        parsed = _json_from_codeblock(raw_threshold["raw"])
    else:
        parsed = raw_threshold if isinstance(raw_threshold, dict) else {}

    # 시장 정규화
    market = state.get("market", "kospi").strip().lower()
    if market in ("코스피", "kospi200", "코스피200"):
        market = "kospi"
    elif market in ("s&p500", "s&p", "spx"):
        market = "sp500"

    # 키워드는 꿈/미신에서 넘어온 거랑 운세가 만든 거 둘 다 가능
    base_keywords = parsed.get("keywords") or []

    # 1) 베타 빡빡하게: LLM이 안 줬을 때만 우리가 디폴트로 조인다
    beta_min = parsed.get("beta_min")
    beta_max = parsed.get("beta_max")

    if beta_min is None and beta_max is None:
        # 아무것도 없으면 중립 구간으로
        beta_min, beta_max = 0.9, 1.2
    elif beta_min is None and beta_max is not None:
        beta_min = max(0.0, beta_max - 0.6)
    elif beta_min is not None and beta_max is None:
        beta_max = beta_min + 0.6

    # 너무 넓으면 조이기 (최대 폭 1.2)
    if (beta_max - beta_min) > 1.2:
        center = (beta_min + beta_max) / 2
        beta_min = max(0.0, center - 0.6)
        beta_max = center + 0.6

    parsed["beta_min"] = float(beta_min)
    parsed["beta_max"] = float(beta_max)

    # 1. 전시장 코사인 (섹터/산업 무시하고 키워드만)
    t1 = {
        "keywords": base_keywords,
        "beta_min": parsed["beta_min"],
        "beta_max": parsed["beta_max"],
        "sim_threshold": parsed.get("sim_threshold", 0.22),
    }
    stocks = get_stock(t1, market=market, topk=5)

    # 2. 섹터/산업으로 좁히기
    if not stocks and (parsed.get("sectors") or parsed.get("industries")):
        t2 = {
            **parsed,
            # 섹터/산업 필드는 그대로
        }
        stocks = get_stock(t2, market=market, topk=5)

    # 3. 좁은 데서 다시 코사인 (임계값 낮춰서)
    if not stocks and (parsed.get("sectors") or parsed.get("industries")):
        t3 = {
            **parsed,
            "sim_threshold": 0.05,
        }
        stocks = get_stock(t3, market=market, topk=5)

    # 4. 그래도 없으면 같은 베타 대역에서 랜덤
    if not stocks:
        t4 = {
            "keywords": [],
            "beta_min": parsed["beta_min"],
            "beta_max": parsed["beta_max"],
        }
        stocks = get_stock(t4, market=market, topk=5)

    state["threshold"] = parsed
    state["candidate"] = stocks or []
    return state


def report_node(state: FortuneState) -> FortuneState:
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

    # 꿈/미신을 LLM이 빠뜨리지 않도록 텍스트로 박아넣음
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

    # 👉 여기서 무조건 꿈/미신 섹션을 박는다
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

    state["report_markdown"] = "\n".join(parts)
    return state


def report_observe_node(state: FortuneState) -> FortuneState:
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
    state["report_markdown"] = resp.choices[0].message.content
    return state


# ---------------------------------------------------------------------------
# 라우터 / 그래프
# ---------------------------------------------------------------------------
def core_router(state: FortuneState) -> str:
    missing = state.get("missing_fields") or []
    return "ask_more_info" if missing else "collect_fortune"


def confidence_router(state: FortuneState) -> str:
    return state["llm_confidence"]["decision"]


def build_graph():
    workflow = StateGraph(FortuneState)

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

    workflow.set_entry_point("check_core")

    workflow.add_conditional_edges(
        "check_core",
        core_router,
        {
            "ask_more_info": "ask_more_info",
            "collect_fortune": "collect_fortune",
        },
    )

    workflow.add_edge("collect_fortune", "collect_signal")
    workflow.add_edge("collect_signal", "llm_confidence")

    workflow.add_conditional_edges(
        "llm_confidence",
        confidence_router,
        {
            "proceed": "merge_context",
            "ask_more_info": "ask_more_info",
            "fallback_observe": "report_observe",
        },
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

    init_state: FortuneState = {
        "user_message": "오늘 검은 고양이 꿈꿈 꿨어. 뭐 사?",
        "birthdate": "2002-09-21",
        "gender": "male",
        "market": "sp500",
        "personal_query": "검은 고양이 꿈",
    }

    config = {"configurable": {"thread_id": "test_session_1"}}
    out = app.invoke(init_state, config)

    pprint(out)
    print("\n===== REPORT =====")
    print(out.get("report_markdown") or out.get("ask_message"))
