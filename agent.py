"""
CogniQuery Agent – Groq‑powered assistant with web search & calculator.
Uses native LangChain tool calling for rock‑solid execution.
"""
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from tools import web_search, calculator

load_dotenv()

# ─── Model & Tools ──────────────────────────────────────────
LLM = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2,
)

TOOLS = [web_search, calculator]
LLM_WITH_TOOLS = LLM.bind_tools(TOOLS)

SYSTEM_PROMPT = (
    "You are CogniQuery, an expert AI research assistant. "
    "You have access to two tools:\n"
    "1. web_search(query) – returns live web results with titles, links, and snippets.\n"
    "2. calculator(expression) – evaluates a math expression and returns the result.\n\n"
    "Guidelines:\n"
    "- For any question about recent events, facts, or information you are unsure of, use web_search.\n"
    "- For any arithmetic or mathematical question, use calculator.\n"
    "- When you receive tool results, always cite the source if a link is provided.\n"
    "- Keep answers concise, well‑structured, and under 3 paragraphs.\n"
    "- If a tool fails, acknowledge it briefly and provide your best answer based on your knowledge."
)


def run_agent(user_input: str) -> str:
    """
    Execute the agent for a single user query.
    Handles tool calling loop internally.
    """
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)]

    # First call
    response = LLM_WITH_TOOLS.invoke(messages)
    messages.append(response)

    # Continue while there are tool calls
    max_iterations = 3
    for _ in range(max_iterations):
        tool_calls = response.tool_calls if hasattr(response, "tool_calls") else []
        if not tool_calls:
            break  # Final answer

        # Execute each tool call and add results
        for tc in tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_call_id = tc.get("id", "0")

            if tool_name == "web_search":
                # The tool expects a keyword arg 'query' but args may be a dict with '__arg1' or just the argument
                query = tool_args.get("query") or tool_args.get("__arg1") or str(list(tool_args.values())[0]) if tool_args else ""
                result = web_search.invoke({"query": query})
            elif tool_name == "calculator":
                expression = tool_args.get("expression") or tool_args.get("__arg1") or str(list(tool_args.values())[0]) if tool_args else ""
                result = calculator.invoke({"expression": expression})
            else:
                result = f"Unknown tool: {tool_name}"

            messages.append(ToolMessage(content=str(result), tool_call_id=tool_call_id))

        # Follow‑up call with tool results
        response = LLM_WITH_TOOLS.invoke(messages)
        messages.append(response)

    return response.content