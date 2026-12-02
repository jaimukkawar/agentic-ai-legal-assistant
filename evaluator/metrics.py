"""
metrics.py — Evaluation engine: Faithfulness, Cost, Latency.
Gemini-compatible version.
"""

from __future__ import annotations

import json
import re
import time

from dataclasses import dataclass, field
from typing import List, Any

from langchain_core.documents import Document


# =========================================================
# MODEL PRICING
# =========================================================

# Prices are USD per 1 million tokens.
# Update these values using the current official pricing
# for the model you actually use.
#
# Zero means pricing has not been configured.

MODEL_PRICING = {

    "gemini-3.5-flash": {
        "input": 0.0,
        "output": 0.0,
    },

}


# =========================================================
# FAITHFULNESS PROMPT
# =========================================================

FAITHFULNESS_PROMPT = """
You are a strict fact-checking judge for legal AI systems.

Task:
Decide what fraction of the ANSWER's factual claims
are directly supported by the CONTEXT.

ANSWER:
{answer}

CONTEXT:
{context}

Instructions:

1. List each factual claim in the answer.
2. Mark each as SUPPORTED or UNSUPPORTED.
3. Use only the supplied context.
4. Compute supported claims divided by total claims.
5. Do not assume facts not present in the context.
6. If there are no factual claims, use a score of 1.0.

Respond with valid JSON only:

{
  "total_claims": 0,
  "supported_claims": 0,
  "faithfulness_score": 0.0,
  "unsupported": []
}
"""


# =========================================================
# EVALUATION RESULT
# =========================================================

@dataclass
class EvalResult:

    faithfulness: float = 0.0

    latency_seconds: float = 0.0

    input_tokens: int = 0

    output_tokens: int = 0

    cost_usd: float = 0.0

    model: str = "gemini-3.5-flash"

    unsupported_claims: List[str] = field(
        default_factory=list
    )

    def to_dict(self) -> dict:

        return {

            "faithfulness": round(
                self.faithfulness,
                3,
            ),

            "latency_s": round(
                self.latency_seconds,
                2,
            ),

            "input_tokens": self.input_tokens,

            "output_tokens": self.output_tokens,

            "cost_usd": round(
                self.cost_usd,
                6,
            ),

            "model": self.model,
        }


# =========================================================
# EXTRACT MODEL RESPONSE
# =========================================================

def _extract_response_text(response: Any) -> str:

    content = getattr(
        response,
        "content",
        response,
    )

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, dict):

                parts.append(
                    str(item.get("text", ""))
                )

            else:

                parts.append(
                    str(item)
                )

        return "\n".join(parts)

    return str(content)


# =========================================================
# PARSE JSON RESPONSE
# =========================================================

def _parse_json_response(text: str) -> dict:

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
    )

    text = re.sub(
        r"\s*```$",
        "",
        text,
    )

    start = text.find("{")

    end = text.rfind("}") + 1

    if start == -1 or end == 0:

        raise ValueError(
            "No JSON object found in model response."
        )

    return json.loads(
        text[start:end]
    )


# =========================================================
# FAITHFULNESS EVALUATION
# =========================================================

def evaluate_faithfulness(
    answer: str,
    docs: List[Document],
    llm: Any,
) -> tuple[float, List[str]]:

    """
    Evaluate whether the generated answer is supported
    by the retrieved documents.

    Returns:
        faithfulness_score
        unsupported_claims
    """

    if not docs:

        return 0.0, [
            "No supporting documents were retrieved."
        ]

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )[:4000]

    prompt = FAITHFULNESS_PROMPT.format(
        answer=answer,
        context=context,
    )

    try:

        response = llm.invoke(
            prompt
        )

        text = _extract_response_text(
            response
        )

        data = _parse_json_response(
            text
        )

        score = float(
            data.get(
                "faithfulness_score",
                0.0,
            )
        )

        unsupported = data.get(
            "unsupported",
            [],
        )

        if not isinstance(unsupported, list):
            unsupported = []

        score = min(
            max(score, 0.0),
            1.0,
        )

        return score, unsupported

    except Exception as error:

        print(
            "Faithfulness evaluation error:",
            str(error),
        )

        return 0.0, [
            "Faithfulness evaluation could not be completed."
        ]


# =========================================================
# COST CALCULATION
# =========================================================

def calculate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:

    """
    Calculate estimated API cost in USD.
    """

    pricing = MODEL_PRICING.get(
        model,
        {
            "input": 0.0,
            "output": 0.0,
        },
    )

    cost = (
        input_tokens * pricing["input"]
        +
        output_tokens * pricing["output"]
    ) / 1_000_000

    return cost


# =========================================================
# LATENCY TIMER
# =========================================================

class LatencyTimer:

    """
    Context manager for measuring elapsed seconds.
    """

    def __init__(self):

        self.elapsed = 0.0

        self._start = None

    def __enter__(self):

        self._start = time.perf_counter()

        return self

    def __exit__(self, *_):

        self.elapsed = (
            time.perf_counter() - self._start
        )