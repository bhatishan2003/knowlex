"""
Query Transformation Layer:
- Query Rewriting (clean, search-ready form)
- Query Expansion & Multi-Query Retrieval (LLM-generated sub-queries + deterministic fallback)
- HyDE (Hypothetical Document Embeddings)
"""

from __future__ import annotations

import json
import re

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger("rag.query_transform")


def rewrite_query(question: str) -> str:
    """Normalize whitespace and strip conversational filler for cleaner retrieval."""
    cleaned = re.sub(r"\s+", " ", question).strip()
    cleaned = re.sub(
        r"^(?:can you |could you |please |tell me |explain )+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned or question.strip()


async def _call_configured_llm(system_prompt: str, user_prompt: str) -> str | None:
    """Call whichever LLM provider is configured, or return None if in extractive mode."""
    settings = get_settings()
    provider = settings.LLM_PROVIDER.lower()

    if provider == "auto":
        if settings.GROQ_API_KEY:
            provider = "groq"
        elif settings.OPENAI_API_KEY:
            provider = "openai"
        elif settings.GEMINI_API_KEY:
            provider = "gemini"
        else:
            return None

    try:
        if provider == "groq" and settings.GROQ_API_KEY:
            return await _post_openai_chat(
                "https://api.groq.com/openai/v1/chat/completions",
                settings.GROQ_API_KEY,
                settings.GROQ_MODEL,
                system_prompt,
                user_prompt,
            )
        if provider == "openai" and settings.OPENAI_API_KEY:
            return await _post_openai_chat(
                "https://api.openai.com/v1/chat/completions",
                settings.OPENAI_API_KEY,
                settings.LLM_MODEL,
                system_prompt,
                user_prompt,
            )
        if provider == "gemini" and settings.GEMINI_API_KEY:
            model = settings.LLM_MODEL if "gemini" in settings.LLM_MODEL else "gemini-2.0-flash"
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
                f":generateContent?key={settings.GEMINI_API_KEY}"
            )
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(
                    url,
                    json={
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": 0.2},
                    },
                )
                resp.raise_for_status()
                cands = resp.json().get("candidates", [])
                if cands:
                    return "".join(
                        p.get("text", "") for p in cands[0].get("content", {}).get("parts", [])
                    ).strip()
        if provider == "ollama":
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(
                    f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                    json={
                        "model": settings.OLLAMA_MODEL,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                return resp.json()["message"]["content"].strip()
    except Exception as exc:
        logger.warning("Query transformation LLM call failed (%s); using fallback.", exc)

    return None


async def _post_openai_chat(
    url: str, api_key: str, model: str, system_prompt: str, user_prompt: str
) -> str:
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


async def expand_query(question: str, max_sub_queries: int = 3) -> list[str]:
    """
    Generate targeted sub-queries for multi-query retrieval.
    Always includes the rewritten original query first.
    """
    base = rewrite_query(question)
    system = (
        "You decompose a scientific research question into focused search sub-queries. "
        "Return ONLY a JSON array of 3 short, distinct search queries covering key mechanisms, "
        "comparisons, and terminology."
    )
    raw = await _call_configured_llm(system, f"Question: {base}")

    sub_queries: list[str] = [base]
    if raw:
        try:
            match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
            parsed = json.loads(match.group(0) if match else raw)
            if isinstance(parsed, list):
                for item in parsed:
                    s = str(item).strip()
                    if s and s.lower() not in {q.lower() for q in sub_queries}:
                        sub_queries.append(s)
        except Exception:
            for line in raw.splitlines():
                cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip().strip('"')
                if cleaned and cleaned.lower() not in {q.lower() for q in sub_queries}:
                    sub_queries.append(cleaned)

    # Deterministic fallback if LLM didn't produce extra sub-queries
    if len(sub_queries) == 1:
        keywords = [
            w
            for w in re.findall(r"[A-Za-z0-9\-]{3,}", base)
            if w.lower()
            not in {"how", "does", "what", "why", "the", "and", "for", "with", "improve"}
        ]
        if keywords:
            sub_queries.append(" ".join(keywords) + " algorithm mechanism")
            sub_queries.append(" ".join(keywords) + " experiments results comparison")

    return sub_queries[: 1 + max_sub_queries]


async def generate_hyde_document(question: str) -> str | None:
    """
    Generate a Hypothetical Document Embedding (HyDE) passage:
    a concise technical paragraph that looks like an excerpt from a research paper
    answering the user's question.
    """
    base = rewrite_query(question)
    system = (
        "Write a concise, technical 1-paragraph excerpt as it would appear in a peer-reviewed "
        "AI/ML research paper answering the question. Use precise terminology and notation. "
        "Do not add conversational preamble."
    )
    return await _call_configured_llm(system, f"Question: {base}")
