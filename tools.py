"""
CogniQuery Tools – Web search & Calculator.
Uses DuckDuckGo (ddgs) for real-time web results.
"""
import re
from langchain.tools import tool
from ddgs import DDGS
import numexpr


def _sanitize(text: str, max_len: int = 600) -> str:
    """Strip control characters, collapse whitespace, and truncate."""
    text = re.sub(r'[^\x20-\x7E\u00A0-\u00FF]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:max_len]


@tool
def web_search(query: str) -> str:
    """
    Search the web using DuckDuckGo.
    Returns top 3 titles, links, and snippets.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))

        if not results:
            return "No web results found."

        parts = []
        for r in results:
            title = _sanitize(r.get('title', 'No title'))
            href = _sanitize(r.get('href', ''), 300)
            body = _sanitize(r.get('body', 'No snippet'), 500)
            parts.append(f"Title: {title}\nLink: {href}\nSnippet: {body}")

        return "\n\n".join(parts)
    except Exception as e:
        return f"Web search error: {str(e)[:200]}"


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.
    Supports basic operators and common math functions.
    """
    try:
        result = numexpr.evaluate(expression).item()
        return str(result)
    except Exception as e:
        return f"Calculator error: {str(e)[:100]}"