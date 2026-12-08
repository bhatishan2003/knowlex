"""
Prompt Construction & LLM Generation Layer.

Builds citation-grounded prompts from retrieved chunks and calls the configured
LLM provider (OpenAI, Gemini, Ollama) or falls back to a clean extractive summary
when no LLM API key is configured.
"""

from __future__ import annotations

import json
import re

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag.vector_store import RetrievedChunk

logger = get_logger("rag.llm")

SYSTEM_PROMPT = (
    "You are Knowlex, an expert AI research assistant. Answer the user's question "
    "using ONLY the provided research paper excerpts. Cite your claims inline using "
    "bracketed numbers like [1], [2] that correspond to the numbered sources in the context. "
    "If the provided context does not contain enough information to answer the question, "
    "state that clearly rather than guessing."
)


def construct_rag_prompt(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    """
    Construct (system_prompt, user_prompt) with numbered source blocks for citations.
    """
    context_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        page_info = (
            f"p. {chunk.page_start}"
            if chunk.page_start and chunk.page_start == chunk.page_end
            else (
                f"pp. {chunk.page_start}-{chunk.page_end}"
                if chunk.page_start and chunk.page_end
                else "p. ?"
            )
        )
        header = (
            f'[{idx}] Paper: "{chunk.paper_title}" ({chunk.paper_id})'
            f" | Section: {chunk.section_path or chunk.section_heading or 'Unknown'}"
            f" | {page_info}"
            f" | Type: {chunk.content_type}"
        )
        context_blocks.append(f"{header}\n{chunk.text}")

    context_str = "\n\n---\n\n".join(context_blocks)
    user_prompt = (
        f"Context Excerpts:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f"Provide a clear, accurate, well-structured answer with inline citations [1], [2], etc."
    )
    return SYSTEM_PROMPT, user_prompt


async def call_llm_text(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
) -> tuple[str | None, str]:
    """
    Call the configured LLM provider (Groq, OpenAI, Gemini, Ollama).
    Returns (response_text, model_label), or (None, "extractive-fallback") if no LLM is configured.
    """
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
            return None, "extractive-fallback"

    try:
        if provider == "groq" and settings.GROQ_API_KEY:
            text = await _call_openai_compatible(
                url="https://api.groq.com/openai/v1/chat/completions",
                api_key=settings.GROQ_API_KEY,
                model=settings.GROQ_MODEL,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
            return text, f"groq:{settings.GROQ_MODEL}"

        if provider == "openai" and settings.OPENAI_API_KEY:
            text = await _call_openai_compatible(
                url="https://api.openai.com/v1/chat/completions",
                api_key=settings.OPENAI_API_KEY,
                model=settings.LLM_MODEL,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
            return text, f"openai:{settings.LLM_MODEL}"

        if provider == "gemini" and settings.GEMINI_API_KEY:
            model = settings.LLM_MODEL if "gemini" in settings.LLM_MODEL else "gemini-2.0-flash"
            text = await _call_gemini(settings.GEMINI_API_KEY, model, system_prompt, user_prompt)
            return text, f"gemini:{model}"

        if provider == "ollama":
            text = await _call_ollama(
                settings.OLLAMA_BASE_URL, settings.OLLAMA_MODEL, system_prompt, user_prompt
            )
            return text, f"ollama:{settings.OLLAMA_MODEL}"
    except Exception as exc:
        logger.warning("LLM provider '%s' failed (%s); falling back.", provider, exc)

    return None, "extractive-fallback"


def extract_json_from_llm(raw: str | None) -> dict | list | None:
    """Best-effort JSON extraction from an LLM response (handles ```json fences)."""
    if not raw:
        return None
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
        if obj_match:
            try:
                return json.loads(obj_match.group(1))
            except Exception:
                return None
    return None


async def generate_answer(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    """
    Generate an answer from the question and retrieved chunks.

    Returns:
        (answer_text, provider_model_label)
    """
    if not chunks:
        return (
            "No relevant passages were found in the indexed papers for your question. "
            "Make sure your papers have been indexed into Qdrant first.",
            "none",
        )

    settings = get_settings()
    provider = settings.LLM_PROVIDER.lower()
    system_prompt, user_prompt = construct_rag_prompt(question, chunks)

    if provider == "auto":
        if settings.GROQ_API_KEY:
            provider = "groq"
        elif settings.OPENAI_API_KEY:
            provider = "openai"
        elif settings.GEMINI_API_KEY:
            provider = "gemini"
        else:
            provider = "extractive"

    if provider == "groq":
        if not settings.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        answer = await _call_openai_compatible(
            url="https://api.groq.com/openai/v1/chat/completions",
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return answer, f"groq:{settings.GROQ_MODEL}"

    if provider == "openai":
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        answer = await _call_openai_compatible(
            url="https://api.openai.com/v1/chat/completions",
            api_key=settings.OPENAI_API_KEY,
            model=settings.LLM_MODEL,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return answer, f"openai:{settings.LLM_MODEL}"

    if provider == "gemini":
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        model = settings.LLM_MODEL if "gemini" in settings.LLM_MODEL else "gemini-2.0-flash"
        answer = await _call_gemini(settings.GEMINI_API_KEY, model, system_prompt, user_prompt)
        return answer, f"gemini:{model}"

    if provider == "ollama":
        answer = await _call_ollama(
            settings.OLLAMA_BASE_URL, settings.OLLAMA_MODEL, system_prompt, user_prompt
        )
        return answer, f"ollama:{settings.OLLAMA_MODEL}"

    # Extractive fallback when no external LLM key is configured
    return _extractive_fallback(question, chunks), "extractive-fallback"


async def _call_openai_compatible(
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
) -> str:
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


async def _call_gemini(api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            url,
            json={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.2},
            },
        )
        resp.raise_for_status()
        candidates = resp.json().get("candidates", [])
        if not candidates:
            return "No response returned by Gemini."
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()


async def _call_ollama(base_url: str, model: str, system_prompt: str, user_prompt: str) -> str:
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def _extractive_fallback(question: str, chunks: list[RetrievedChunk]) -> str:
    """
    Deterministic fallback when no LLM API key is configured.
    Presents the top retrieved passages with inline citations.
    """
    lines = [
        f'Top retrieved passages for: "{question}" '
        "(set OPENAI_API_KEY, GEMINI_API_KEY, or LLM_PROVIDER=ollama for full LLM synthesis):\n"
    ]
    for idx, chunk in enumerate(chunks, start=1):
        snippet = chunk.text[:400].replace("\n", " ").strip()
        if len(chunk.text) > 400:
            snippet += "..."
        lines.append(
            f"- [{idx}] **{chunk.paper_title}** ({chunk.section_path or chunk.section_heading}): "
            f"{snippet}"
        )
    return "\n".join(lines)
