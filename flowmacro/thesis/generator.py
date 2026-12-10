import json
from dataclasses import dataclass
from datetime import date
import requests
from loguru import logger
from flowmacro.config import settings

_MODEL = "anthropic/claude-sonnet-4-5"
_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

_SYSTEM_PROMPT = """\
คุณคือนักวิเคราะห์เศรษฐกิจมหภาค (Global Macro Analyst) ที่เชี่ยวชาญด้าน regime-based investing
ตอบเป็นภาษาไทย กระชับ ตรงประเด็น ไม่เยิ่นเย้อ

ตอบเป็น JSON เท่านั้น ตาม schema นี้:
{
  "recommendation": "คำแนะนำสั้น 1-2 ประโยค",
  "conviction": <int 1-10>,
  "reasoning": "เหตุผล 2-3 ประโยค",
  "risks": "ความเสี่ยงหลัก 1-2 ประโยค"
}

หน้าที่: อธิบายสัดส่วนพอร์ตที่โมเดลคำนวณมาแล้ว (ให้มาใน context) และความเสี่ยงของมัน
ห้ามเสนอสัดส่วนอื่น และห้ามขัดกับระดับสัญญาณที่ให้มา (อ่อน/กลาง/แรง)
ถ้าระดับสัญญาณ = อ่อน ให้ conviction ไม่เกิน 4

conviction 1-10:
1-3 = ไม่มั่นใจ / signal หลอก
4-6 = กลางๆ / รอยืนยัน
7-9 = มั่นใจดี
10 = Strong conviction (ใช้ได้แค่เมื่อ signal ชัดเจนทุกด้าน)
"""


@dataclass
class ThesisResult:
    run_date: date
    regime: str
    confidence: float
    growth_score: float
    inflation_score: float
    recommendation: str
    conviction: int
    reasoning: str
    risks: str
    model: str = _MODEL


def generate_thesis(
    regime: str,
    confidence: float,
    growth_score: float,
    inflation_score: float,
    context: str = "",
) -> ThesisResult:
    """Call OpenRouter to generate a macro thesis for the current regime.

    Raises ValueError if the API key is missing or the response fails validation.
    """
    if not settings.openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY is not set")

    user_msg = (
        f"วันที่: {date.today()}\n"
        f"Regime: {regime}\n"
        f"Dominant regime probability (V3 softmax): {confidence:.1f}%\n"
        f"Growth Score: {growth_score:.1f} / 100 (50 = neutral)\n"
        f"Inflation Score: {inflation_score:.1f} / 100 (50 = neutral)\n"
        f"(each axis = weighted mean of indicators scaled 0-100: mostly 5-year percentiles; "
        f"breakeven and CPI use a fixed scale where 2% = 50)\n"
        + (f"\n{context}\n" if context else "")
        + "\nอธิบายสัดส่วนนี้และความเสี่ยงเป็น macro thesis"
    )

    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/flowmacro",
        "X-Title": "FlowMacro",
    }
    payload = {
        "model": _MODEL,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.3,
        "max_tokens": 512,
    }

    resp = requests.post(_OPENROUTER_URL, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()

    raw_content = resp.json()["choices"][0]["message"]["content"]
    logger.debug(f"OpenRouter raw response: {raw_content[:200]}")

    validated = _validate(raw_content)
    return ThesisResult(
        run_date=date.today(),
        regime=regime,
        confidence=confidence,
        growth_score=growth_score,
        inflation_score=inflation_score,
        **validated,
        model=_MODEL,
    )


def _validate(content: str) -> dict:
    """Parse and validate LLM JSON output. Raises ValueError on schema violations."""
    # Strip markdown code fences if present
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM response is not valid JSON: {exc}\nContent: {content[:300]}")

    required = {"recommendation", "conviction", "reasoning", "risks"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"LLM response missing fields: {missing}")

    conviction = data["conviction"]
    if not isinstance(conviction, int) or not (1 <= conviction <= 10):
        raise ValueError(f"conviction must be int 1-10, got: {conviction!r}")

    for field in ("recommendation", "reasoning", "risks"):
        if not isinstance(data[field], str) or not data[field].strip():
            raise ValueError(f"'{field}' must be a non-empty string")

    return {
        "recommendation": data["recommendation"].strip(),
        "conviction": conviction,
        "reasoning": data["reasoning"].strip(),
        "risks": data["risks"].strip(),
    }


def save_thesis(result: ThesisResult, client=None) -> str:
    """Save thesis to Supabase thesis_runs table. Returns the inserted row id."""
    if client is None:
        from flowmacro.data.store import _client
        client = _client()

    row = {
        "run_date":        str(result.run_date),
        "regime":          result.regime,
        "confidence":      result.confidence,
        "growth_score":    result.growth_score,
        "inflation_score": result.inflation_score,
        "recommendation":  result.recommendation,
        "conviction":      result.conviction,
        "reasoning":       result.reasoning,
        "risks":           result.risks,
        "model":           result.model,
    }
    resp = client.table("thesis_runs").insert(row).execute()
    row_id = resp.data[0]["id"] if resp.data else "unknown"
    logger.info(f"Thesis saved: id={row_id}, conviction={result.conviction}")
    return str(row_id)


def thesis_context(probs: dict[str, float], signal: str, weights: dict[str, float],
                   changes: str, stale: list[str], cot: dict[str, float]) -> str:
    """What the model decided, for the thesis to explain (issue #13)."""
    ranked = ", ".join(f"{r} {p * 100:.1f}%" for r, p in sorted(probs.items(), key=lambda kv: -kv[1]))
    held = ", ".join(f"{a} {w * 100:.1f}%" for a, w in sorted(weights.items(), key=lambda kv: -kv[1])
                     if a.upper() != "CASH" and w >= 0.005)
    cash = max(0.0, 1 - sum(w for a, w in weights.items() if a.upper() != "CASH"))
    lines = [f"All four regime probabilities: {ranked}",
             f"Signal level: {signal}",
             f"Model's final allocation: {held}, cash {cash * 100:.1f}%",
             f"Changes from last week: {changes or 'none'}",
             f"Stale indicators (left out of the score): {', '.join(stale) or 'none'}"]
    if cot:
        lines.append("COT net/open-interest score (0-100): " + ", ".join(f"{k} {v:.0f}" for k, v in cot.items()))
    return "\n".join(lines)
