from __future__ import annotations

import os
import time
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Iterable

from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class LLMRoleConfig:
    provider: str
    model: str
    temperature: float = 0.2
    max_tokens: Optional[int] = None
    timeout_s: float = 60.0

    # Optional explicit keys/base urls (useful for DeepSeek/Ollama OpenAI-compatible)
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None

    fallback_provider: Optional[str] = None
    fallback_model: Optional[str] = None
    fallback_api_key_env: Optional[str] = None
    fallback_base_url: Optional[str] = None

    retries: int = 0
    backoff_s: float = 0.5


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.getenv(key)
    return v if v is not None and v != "" else default


def _env_float(key: str, default: float) -> float:
    v = _env(key, None)
    return float(v) if v is not None else default


def _env_int(key: str, default: Optional[int]) -> Optional[int]:
    v = _env(key, None)
    return int(v) if v is not None else default


def _norm_provider(p: str) -> str:
    return (p or "").strip().lower().replace("-", "_")


def _load_role_config(role: str) -> LLMRoleConfig:
    """
    Env convention (global defaults):
      LLM_PROVIDER / LLM_MODEL / LLM_TEMPERATURE / LLM_MAX_TOKENS / LLM_TIMEOUT_S
      LLM_API_KEY_ENV / LLM_BASE_URL / LLM_RETRIES / LLM_BACKOFF_S

    Per-role overrides:
      LLM_<ROLE>_PROVIDER / LLM_<ROLE>_MODEL / ...
      LLM_<ROLE>_FALLBACK_PROVIDER / LLM_<ROLE>_FALLBACK_MODEL / ...
    """
    r = role.upper()

    provider = _env(f"LLM_{r}_PROVIDER", _env("LLM_PROVIDER", "anthropic"))
    model = _env(f"LLM_{r}_MODEL", _env("LLM_MODEL", "claude-3-5-sonnet-latest"))

    temperature = _env_float(f"LLM_{r}_TEMPERATURE", _env_float("LLM_TEMPERATURE", 0.2))
    max_tokens = _env_int(f"LLM_{r}_MAX_TOKENS", _env_int("LLM_MAX_TOKENS", None))
    timeout_s = _env_float(f"LLM_{r}_TIMEOUT_S", _env_float("LLM_TIMEOUT_S", 60.0))

    api_key_env = _env(f"LLM_{r}_API_KEY_ENV", _env("LLM_API_KEY_ENV", None))
    base_url = _env(f"LLM_{r}_BASE_URL", _env("LLM_BASE_URL", None))

    retries = _env_int(f"LLM_{r}_RETRIES", _env_int("LLM_RETRIES", 0)) or 0
    backoff_s = _env_float(f"LLM_{r}_BACKOFF_S", _env_float("LLM_BACKOFF_S", 0.5))

    fb_provider = _env(f"LLM_{r}_FALLBACK_PROVIDER", _env("LLM_FALLBACK_PROVIDER", None))
    fb_model = _env(f"LLM_{r}_FALLBACK_MODEL", _env("LLM_FALLBACK_MODEL", None))
    fb_api_key_env = _env(f"LLM_{r}_FALLBACK_API_KEY_ENV", _env("LLM_FALLBACK_API_KEY_ENV", None))
    fb_base_url = _env(f"LLM_{r}_FALLBACK_BASE_URL", _env("LLM_FALLBACK_BASE_URL", None))

    return LLMRoleConfig(
        provider=provider or "anthropic",
        model=model or "claude-3-5-sonnet-latest",
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_s=float(timeout_s),
        api_key_env=api_key_env,
        base_url=base_url,
        fallback_provider=fb_provider,
        fallback_model=fb_model,
        fallback_api_key_env=fb_api_key_env,
        fallback_base_url=fb_base_url,
        retries=retries,
        backoff_s=backoff_s,
    )


def _build_single_llm(cfg: LLMRoleConfig) -> BaseChatModel:
    """
    Provider implementations.
    """
    p = _norm_provider(cfg.provider)

    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=cfg.model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.timeout_s,
        )

    # OpenAI official
    if p == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=cfg.model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.timeout_s,
            api_key=_env("OPENAI_API_KEY"),
            base_url=_env("OPENAI_BASE_URL", None),  # optional
        )

    # DeepSeek: OpenAI-compatible endpoint
    if p == "deepseek":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=cfg.model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.timeout_s,
            api_key=_env("DEEPSEEK_API_KEY"),
            base_url=_env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        )

    # Ollama: OpenAI-compatible endpoint
    if p in {"ollama", "ollama_openai"}:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=cfg.model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.timeout_s,
            api_key=_env("OLLAMA_API_KEY", "ollama"),
            base_url=_env("OLLAMA_OPENAI_BASE_URL", "http://localhost:11434/v1"),
        )

    # Generic OpenAI-compatible (for Groq, Together, OpenRouter, vLLM, etc.)
    if p in {"openai_compatible", "oaic"}:
        from langchain_openai import ChatOpenAI
        base_url = cfg.base_url or _env("LLM_BASE_URL")
        if not base_url:
            raise ValueError("openai_compatible requires LLM_BASE_URL or LLM_<ROLE>_BASE_URL")

        api_key_env = cfg.api_key_env or _env("LLM_API_KEY_ENV")
        api_key = _env(api_key_env) if api_key_env else _env("LLM_API_KEY")

        api_key = api_key or "dummy"

        return ChatOpenAI(
            model=cfg.model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.timeout_s,
            api_key=api_key,
            base_url=base_url,
        )

    if p == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(
            model=cfg.model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )

    if p in {"google", "gemini"}:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=cfg.model,
            temperature=cfg.temperature,
            max_output_tokens=cfg.max_tokens,
        )

    raise ValueError(
        f"Unsupported LLM provider='{cfg.provider}'. "
        f"Use anthropic|openai|deepseek|ollama|openai_compatible|mistral|google."
    )


class RetryChatModel(BaseChatModel):
    """
    Minimal retry wrapper for transient errors.
    Retries on any exception; you can narrow this later if you want.
    """
    def __init__(self, inner: BaseChatModel, retries: int, backoff_s: float):
        super().__init__()
        self._inner = inner
        self._retries = max(0, int(retries))
        self._backoff_s = max(0.0, float(backoff_s))

    @property
    def _llm_type(self) -> str:
        return "retry_chat_model"

    def invoke(self, input, config=None, **kwargs):
        last_exc: Optional[Exception] = None
        for attempt in range(self._retries + 1):
            try:
                return self._inner.invoke(input, config=config, **kwargs)
            except Exception as e:
                last_exc = e
                if attempt < self._retries:
                    sleep_s = self._backoff_s * (2 ** attempt)
                    logger.warning("LLM invoke failed (attempt %d/%d). Retrying in %.2fs: %s",
                                   attempt + 1, self._retries + 1, sleep_s, e)
                    time.sleep(sleep_s)
                else:
                    raise
        raise last_exc


class FallbackChatModel(BaseChatModel):
    """
    Minimal fallback wrapper:
    tries primary.invoke(); if fails, uses fallback.invoke().
    """
    def __init__(self, primary: BaseChatModel, fallback: BaseChatModel):
        super().__init__()
        self._primary = primary
        self._fallback = fallback

    @property
    def _llm_type(self) -> str:
        return "fallback_chat_model"

    def invoke(self, input, config=None, **kwargs):
        try:
            return self._primary.invoke(input, config=config, **kwargs)
        except Exception as e:
            logger.warning("Primary LLM failed, using fallback. Error: %s", e)
            return self._fallback.invoke(input, config=config, **kwargs)


def _maybe_wrap_retry(llm: BaseChatModel, cfg: LLMRoleConfig) -> BaseChatModel:
    if cfg.retries and cfg.retries > 0:
        return RetryChatModel(llm, retries=cfg.retries, backoff_s=cfg.backoff_s)
    return llm


@lru_cache(maxsize=32)
def get_llm(role: str = "default") -> BaseChatModel:
    """
    role examples: default|analysis|summarization|codegen|verification

    Env example (DeepSeek for codegen, Ollama fallback):
      LLM_CODEGEN_PROVIDER=deepseek
      LLM_CODEGEN_MODEL=deepseek-coder
      LLM_CODEGEN_FALLBACK_PROVIDER=ollama
      LLM_CODEGEN_FALLBACK_MODEL=qwen2.5-coder
      DEEPSEEK_API_KEY=...
    """
    cfg = _load_role_config(role)
    primary = _maybe_wrap_retry(_build_single_llm(cfg), cfg)

    if cfg.fallback_provider and cfg.fallback_model:
        fb_cfg = LLMRoleConfig(
            provider=cfg.fallback_provider,
            model=cfg.fallback_model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_s=cfg.timeout_s,
            api_key_env=cfg.fallback_api_key_env,
            base_url=cfg.fallback_base_url,
            retries=cfg.retries,
            backoff_s=cfg.backoff_s,
        )
        fallback = _maybe_wrap_retry(_build_single_llm(fb_cfg), fb_cfg)
        return FallbackChatModel(primary, fallback)

    return primary
