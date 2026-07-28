"""Base agent with LangChain integration."""
 
from __future__ import annotations
 
from abc import ABC, abstractmethod
from typing import Any
 
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
 
from src.config import get_settings
 
 
class BaseAgent(ABC):
    """Abstract base agent with LangChain LLM."""
 
    def __init__(self, name: str, system_prompt: str):
        self.name = name
        self.system_prompt = system_prompt
        settings = get_settings()
        self.llm = ChatOpenAI(
            model=settings.llm.model,
            temperature=settings.llm.temperature,
            max_tokens=settings.llm.max_tokens,
            api_key=settings.openai_api_key,
        )
 
    @abstractmethod
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute agent logic and return updated state."""
        ...
 
    async def _invoke_llm(self, user_message: str, context: str = "") -> str:
        """Invoke LLM with system prompt and user message."""
        messages = [
            SystemMessage(content=self.system_prompt),
        ]
        if context:
            messages.append(HumanMessage(content=f"Context:\n{context}"))
        messages.append(HumanMessage(content=user_message))
 
        response = await self.llm.ainvoke(messages)
        return response.content