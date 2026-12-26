"""Agent runner, prompts, parsers, and OpenAI-compatible client."""

from .client import ChatClient, LLMResponse, OpenAICompatibleClient
from .parser import extract_xml_tool_calls, parse_recommendation, strip_think_blocks
from .prompts import SYSTEM_PROMPTS, build_user_message, get_system_prompt
from .runner import AgentRunner, EpisodeTrajectory

__all__ = [
    "AgentRunner",
    "ChatClient",
    "EpisodeTrajectory",
    "LLMResponse",
    "OpenAICompatibleClient",
    "SYSTEM_PROMPTS",
    "build_user_message",
    "extract_xml_tool_calls",
    "get_system_prompt",
    "parse_recommendation",
    "strip_think_blocks",
]
