"""Layer 1: LLM Client & Availability Adapter.

Reuses the existing framework's LLM configuration (`ollama`, `gemini`, `rule_based`)
without introducing duplicate heavy dependencies. Supports LangChain clients when
installed (`langchain_ollama`, `langchain_google_genai`) as well as direct HTTP
REST calls via `requests` for local Ollama (`http://localhost:11434`) and Gemini.

Crucially, never falsely reports that LLM reasoning occurred when the LLM is
unavailable or fails; always returns explicit availability and fallback status.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import requests

AgentMode = Literal["ollama", "gemini", "rule_based", "auto"]

DEFAULT_OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON object from raw LLM output, handling markdown fences."""
    if not raw_text or not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    # Strip markdown ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            text = text[first_brace : last_brace + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def probe_ollama_models(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = 2.0,
) -> Tuple[bool, List[str], Optional[str]]:
    """Check whether local Ollama server is reachable and list pulled models."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return False, [], f"Ollama returned HTTP {resp.status_code}."
        data = resp.json()
        models = [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
        return True, models, None
    except Exception as exc:
        return False, [], f"Ollama unreachable ({type(exc).__name__}: {exc})"


def resolve_ollama_model(
    requested_model: Optional[str] = None,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
) -> Tuple[bool, Optional[str], List[str], Optional[str]]:
    """Resolve an Ollama model, checking server reachability first."""
    reachable, models, err = probe_ollama_models(base_url=base_url)
    if not reachable:
        return False, requested_model or DEFAULT_OLLAMA_MODEL, [], err

    if requested_model:
        # Match exact name or tagless prefix (e.g., "llama3.2" -> "llama3.2:latest")
        if requested_model in models:
            return True, requested_model, models, None
        prefix_matches = [m for m in models if m.split(":")[0] == requested_model]
        if prefix_matches:
            return True, prefix_matches[0], models, None
        return (
            False,
            requested_model,
            models,
            f"Requested Ollama model '{requested_model}' is not pulled locally (available: {models}).",
        )

    if not models:
        return False, DEFAULT_OLLAMA_MODEL, [], "Ollama is running but no models are installed."

    for m in models:
        if m.split(":")[0] == DEFAULT_OLLAMA_MODEL:
            return True, m, models, None
    return True, models[0], models, None


class Layer1LLMClient:
    """Unified, transparent LLM client for Layer 1 validation reasoning."""

    def __init__(
        self,
        agent_mode: AgentMode = "ollama",
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: float = 45.0,
        llm_callable: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        self.requested_mode = agent_mode
        self.model_name = model_name
        self.api_key = api_key
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.llm_callable = llm_callable

        self.effective_mode: str = agent_mode
        self.resolved_model: Optional[str] = model_name
        self.available: bool = False
        self.status_message: str = ""
        self.last_error: Optional[str] = None
        self._init_status()

    def _init_status(self) -> None:
        if self.llm_callable is not None:
            self.effective_mode = "custom_callable" if self.requested_mode == "rule_based" else self.requested_mode
            self.resolved_model = self.model_name or "injected-llm"
            self.available = True
            self.status_message = f"LLM configured ({self.effective_mode}: {self.resolved_model})."
            return

        if self.requested_mode == "rule_based":
            self.effective_mode = "rule_based"
            self.resolved_model = None
            self.available = False
            self.status_message = (
                "Deterministic Rule/Fallback mode selected — LLM reasoning disabled."
            )
            return

        if self.requested_mode in ("ollama", "auto"):
            ok, resolved, _, err = resolve_ollama_model(self.model_name, self.ollama_base_url)
            if ok:
                self.effective_mode = "ollama"
                self.resolved_model = resolved
                self.available = True
                self.status_message = f"Ollama LLM available (model: {resolved})."
                return
            if self.requested_mode == "ollama":
                self.effective_mode = "ollama"
                self.resolved_model = self.model_name or DEFAULT_OLLAMA_MODEL
                self.available = False
                self.last_error = err
                self.status_message = (
                    f"Ollama LLM unavailable ({err}) — using Deterministic Fallback mode."
                )
                return

        if self.requested_mode in ("gemini", "auto"):
            key = self.api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if key:
                self.effective_mode = "gemini"
                self.resolved_model = self.model_name or DEFAULT_GEMINI_MODEL
                self.available = True
                self.status_message = f"Google Gemini LLM configured (model: {self.resolved_model})."
                return
            self.effective_mode = "gemini" if self.requested_mode == "gemini" else "auto"
            self.resolved_model = self.model_name or DEFAULT_GEMINI_MODEL
            self.available = False
            self.last_error = "No Gemini API key configured (and local Ollama unavailable)."
            self.status_message = (
                f"LLM unavailable ({self.last_error}) — using Deterministic Fallback mode."
            )
            return

        self.available = False
        self.last_error = f"Unsupported agent_mode '{self.requested_mode}'."
        self.status_message = f"LLM unavailable ({self.last_error}) — using Deterministic Fallback mode."

    def get_status(self, llm_calls_succeeded: int = 0, llm_calls_attempted: int = 0) -> Dict[str, Any]:
        """Return explicit LLM availability and usage status."""
        llm_used = llm_calls_succeeded > 0
        fallback_used = not llm_used
        return {
            "requested_mode": self.requested_mode,
            "provider": self.effective_mode,
            "model": self.resolved_model,
            "available": bool(self.available and (llm_calls_attempted == 0 or llm_used)),
            "llm_used": llm_used,
            "fallback_used": fallback_used,
            "calls_attempted": llm_calls_attempted,
            "calls_succeeded": llm_calls_succeeded,
            "error": self.last_error,
            "status_message": self.status_message,
        }

    def generate_json(self, system_prompt: str, user_prompt: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Invoke the configured LLM and parse a JSON object response.

        Returns ``(parsed_dict, error_message)``. Never raises; returns ``(None, err)``
        so callers can fall back transparently without claiming LLM reasoning occurred.
        """
        if not self.available:
            return None, self.last_error or self.status_message

        if self.llm_callable is not None:
            try:
                raw = self.llm_callable(system_prompt, user_prompt)
                parsed = _extract_json_object(raw)
                if parsed is None:
                    err = "Injected LLM returned non-JSON output."
                    self.last_error = err
                    return None, err
                return parsed, None
            except Exception as exc:
                err = f"LLM callable failed ({type(exc).__name__}: {exc})"
                self.last_error = err
                return None, err

        if self.effective_mode == "ollama":
            return self._call_ollama_json(system_prompt, user_prompt)
        if self.effective_mode == "gemini":
            return self._call_gemini_json(system_prompt, user_prompt)
        return None, f"Unsupported mode: {self.effective_mode}"

    def _call_ollama_json(self, system_prompt: str, user_prompt: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        model = self.resolved_model or DEFAULT_OLLAMA_MODEL
        # 1. Prefer existing project LangChain integration if installed
        try:
            from langchain_ollama import ChatOllama  # type: ignore
            from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

            llm = ChatOllama(model=model, temperature=0.0, format="json")
            resp = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            content = getattr(resp, "content", str(resp))
            parsed = _extract_json_object(content)
            if parsed is not None:
                return parsed, None
        except ImportError:
            pass
        except Exception as exc:
            err = f"ChatOllama call failed ({type(exc).__name__}: {exc})"
            self.last_error = err
            self.available = False
            self.status_message = f"Ollama unavailable ({err}) — using Deterministic Fallback mode."
            return None, err

        # 2. Direct Ollama HTTP /api/chat fallback using requests
        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0},
            }
            resp = requests.post(
                f"{self.ollama_base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )
            if resp.status_code != 200:
                err = f"Ollama HTTP {resp.status_code}: {resp.text[:200]}"
                self.last_error = err
                self.available = False
                self.status_message = f"Ollama unavailable ({err}) — using Deterministic Fallback mode."
                return None, err
            body = resp.json()
            content = body.get("message", {}).get("content", "")
            parsed = _extract_json_object(content)
            if parsed is None:
                err = "Ollama returned invalid JSON response."
                self.last_error = err
                return None, err
            return parsed, None
        except Exception as exc:
            err = f"Ollama request failed ({type(exc).__name__}: {exc})"
            self.last_error = err
            self.available = False
            self.status_message = f"Ollama unavailable ({err}) — using Deterministic Fallback mode."
            return None, err

    def _call_gemini_json(self, system_prompt: str, user_prompt: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        key = self.api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            err = "No Gemini API key provided."
            self.last_error = err
            self.available = False
            return None, err

        model = self.resolved_model or DEFAULT_GEMINI_MODEL
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore
            from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

            llm = ChatGoogleGenerativeAI(
                model=model,
                google_api_key=key,
                temperature=0.0,
            )
            resp = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            content = getattr(resp, "content", str(resp))
            parsed = _extract_json_object(content)
            if parsed is not None:
                return parsed, None
        except ImportError:
            pass
        except Exception as exc:
            err = f"Gemini LangChain call failed ({type(exc).__name__}: {exc})"
            self.last_error = err
            self.available = False
            self.status_message = f"Gemini unavailable ({err}) — using Deterministic Fallback mode."
            return None, err

        # Direct Gemini REST API fallback via requests
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{system_prompt}\n\n{user_prompt}"}
                        ]
                    }
                ],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
            resp = requests.post(url, json=payload, timeout=self.timeout_seconds)
            if resp.status_code != 200:
                err = f"Gemini HTTP {resp.status_code}: {resp.text[:200]}"
                self.last_error = err
                self.available = False
                self.status_message = f"Gemini unavailable ({err}) — using Deterministic Fallback mode."
                return None, err
            data = resp.json()
            candidates = data.get("candidates", [])
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            content = "".join(p.get("text", "") for p in parts)
            parsed = _extract_json_object(content)
            if parsed is None:
                err = "Gemini returned invalid JSON response."
                self.last_error = err
                return None, err
            return parsed, None
        except Exception as exc:
            err = f"Gemini request failed ({type(exc).__name__}: {exc})"
            self.last_error = err
            self.available = False
            self.status_message = f"Gemini unavailable ({err}) — using Deterministic Fallback mode."
            return None, err


__all__ = [
    "Layer1LLMClient",
    "probe_ollama_models",
    "resolve_ollama_model",
]
