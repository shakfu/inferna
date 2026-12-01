"""Single-source chat-template renderer, over llama.cpp's common library.

``LLM._apply_template``, the standalone ``apply_chat_template`` (both
``api.py``) and ``Chat._apply_template`` (``llama/chat.py``) wrap
:func:`apply_template`. The ladder:

  1. ``apply_chat_template`` on a ``core.Model`` or ``LlamaModel``: llama.cpp's jinja engine, as
     llama-server renders. A built-in name (``chatml``, ``llama3``, ...)
     selects ``llama_chat_apply_template``'s fixed formats instead.
  2. On ``TemplateError`` (including a template's own ``raise_exception``),
     the same call with ``use_jinja=False``: llama.cpp's substring-heuristic
     formats for the template.
  3. A model with no template, and no ``template=``: plain ``Role: content``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, cast

from .._native.core import TemplateError

logger = logging.getLogger(__name__)


def apply_template(
    model: Any,
    messages: List[Dict[str, Any]],
    template: Optional[str] = None,
    add_generation_prompt: bool = True,
    enable_thinking: bool = True,
) -> str:
    """Render ``messages`` against ``model``'s chat template.

    Args:
        model: A ``core.Model`` or ``LlamaModel``.
        messages: ``[{"role": ..., "content": ...}, ...]``.
        template: Optional override: a Jinja template string, the name of a
            template stored in the GGUF, or a llama.cpp built-in name
            (``chatml``, ``llama3``, ``gemma``, ...).
        add_generation_prompt: Append the assistant prefix that primes the
            model for a reply. Off for log-likelihood scoring.
        enable_thinking: Sets the template's ``enable_thinking`` variable.
            True matches llama-server; False turns reasoning off in
            templates that read it (Qwen3, ...).

    Returns:
        Formatted prompt string.

    Raises:
        TypeError, ValueError: a malformed message.
        TemplateError: both the Jinja and the built-in formats failed.
    """
    _validate(messages)
    if template:
        tmpl = model.get_default_chat_template_by_name(template) or template
    elif not model.get_default_chat_template():
        return format_messages_simple(messages)
    else:
        tmpl = None

    from ..llama.llama_cpp import chat_builtin_templates

    use_jinja = tmpl not in chat_builtin_templates()
    try:
        return cast(
            str,
            model.apply_chat_template(
                messages,
                template=tmpl,
                use_jinja=use_jinja,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            ),
        )
    except TemplateError as exc:
        if not use_jinja:
            raise
        logger.warning("Jinja chat template failed (%s); using llama.cpp's built-in format", exc)
        return cast(
            str,
            model.apply_chat_template(
                messages,
                template=tmpl,
                use_jinja=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            ),
        )


def _validate(messages: List[Dict[str, Any]]) -> None:
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise TypeError(f"Message at index {i} must be a dict, got {type(msg).__name__}")
        role = msg.get("role")
        if not role or not isinstance(role, str):
            raise ValueError(f"Message at index {i} missing or invalid 'role': {msg!r}")
        if msg.get("content") is None:
            raise ValueError(f"Message at index {i} missing 'content' key")


def get_template(model: Any, template_name: Optional[str] = None) -> str:
    """Look up the chat template string from a model.

    Returns the model's default template when ``template_name`` is None,
    otherwise the named template (or empty string if not present).
    """
    if template_name:
        return cast(str, model.get_default_chat_template_by_name(template_name))
    return cast(str, model.get_default_chat_template())


def format_messages_simple(messages: List[Dict[str, str]]) -> str:
    """Plain ``Role: content`` fallback when no chat template exists."""
    parts: List[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            parts.append(f"System: {content}")
        elif role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"{role.capitalize()}: {content}")
    return "\n\n".join(parts) + "\n\nAssistant:"
