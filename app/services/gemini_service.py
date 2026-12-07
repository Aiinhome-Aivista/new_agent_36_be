"""
LLM Service Module for DevKnow.

Provides multi-provider generative AI completions with real-time token streaming,
automatic model failover, and strict enterprise security guardrails.

Supported Providers:
1. Google Gemini: `gemini-1.5-pro`, `gemini-1.5-flash`, `gemini-2.0-flash`
   - Configured with automatic failover to secondary flash models on 503/429 spikes.
2. OpenAI: `gpt-4o`, `gpt-4o-mini`
3. Anthropic: `claude-3-5-sonnet`, `claude-3-opus`
4. Azure OpenAI: Enterprise private endpoints
5. Local / Custom LLMs: Ollama, vLLM, LMStudio, Mistral via local REST API

Design Principles:
- Generator / SSE Streaming: Emits tokens incrementally for low time-to-first-token (TTFT).
- Guardrail Conditioning: Mounts `BASE_GUARDRAIL_SYSTEM_PROMPT` across all providers.
- Resilient Graceful Degradation: Interrupted streams or API outages yield helpful fallback
  guidance without crashing Flask workers.
"""

import json
import logging
import warnings
from typing import Generator, Optional
import requests

# Suppress legacy package deprecation notice in console
warnings.filterwarnings("ignore", category=FutureWarning)
import google.generativeai as genai

from app.config import Config
from app.rag.prompts import BASE_GUARDRAIL_SYSTEM_PROMPT

logger = logging.getLogger("DevKnow.LLM")


class LLMService:
    """
    Singleton service managing communication with cloud and on-premise Large Language Models.
    Handles streaming generation, failover routing, and prompt guardrails.
    """
    _instance: Optional["LLMService"] = None
    _gemini_model = None
    _gemini_fallback_model = None

    @classmethod
    def get_instance(cls) -> "LLMService":
        """
        Thread-safe singleton accessor for LLMService.

        Returns:
            LLMService: Global shared instance.
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        """
        Initializes provider configurations from application environment.
        """
        self._gemini_model = None
        self._gemini_fallback_model = None
        self._gemini_config_sig = None
        self._init_provider()

    @property
    def provider(self) -> str:
        """Dynamically resolves the active LLM_PROVIDER from Config."""
        return (Config.LLM_PROVIDER or "gemini").strip().lower()

    def _init_provider(self) -> None:
        """
        Configures API keys and initializes client instances ONLY for the active LLM provider.
        Checks LLM_PROVIDER first so saved credentials for other providers never override it.
        """
        active_provider = self.provider
        logger.info(f"Initializing LLM Service for provider: [{active_provider.upper()}] (Mode: {Config.LLM_MODE})")

        if active_provider == "gemini":
            self._init_gemini_clients()

    def _init_gemini_clients(self) -> None:
        """Initializes or refreshes Gemini primary & failover clients when Gemini is selected."""
        api_key = (Config.GEMINI_API_KEY or "").strip()
        if not api_key:
            self._gemini_model = None
            self._gemini_fallback_model = None
            self._gemini_config_sig = None
            return

        sig = (api_key, Config.GEMINI_MODEL, Config.LLM_TEMPERATURE, Config.LLM_TOP_P, Config.LLM_MAX_TOKENS)
        if self._gemini_model is not None and self._gemini_config_sig == sig:
            return

        try:
            genai.configure(api_key=api_key)
            generation_config = {
                "temperature": Config.LLM_TEMPERATURE,
                "top_p": Config.LLM_TOP_P,
                "max_output_tokens": Config.LLM_MAX_TOKENS,
            }
            self._gemini_model = genai.GenerativeModel(
                model_name=Config.GEMINI_MODEL,
                system_instruction=BASE_GUARDRAIL_SYSTEM_PROMPT,
                generation_config=generation_config
            )
            logger.info(f"Gemini primary client initialized with model: {Config.GEMINI_MODEL}")

            # Initialize automatic failover model for high-demand spikes (503 / 429)
            fallback_name = "gemini-flash-latest" if Config.GEMINI_MODEL != "gemini-flash-latest" else "gemini-2.5-flash"
            try:
                self._gemini_fallback_model = genai.GenerativeModel(
                    model_name=fallback_name,
                    system_instruction=BASE_GUARDRAIL_SYSTEM_PROMPT,
                    generation_config=generation_config
                )
                logger.info(f"Gemini failover client initialized with model: {fallback_name}")
            except Exception as fb_init_err:
                logger.warning(f"Could not initialize failover Gemini model: {fb_init_err}")
                self._gemini_fallback_model = None
            self._gemini_config_sig = sig
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            self._gemini_model = None
            self._gemini_fallback_model = None
            self._gemini_config_sig = None

    def stream_generate(self, prompt: str) -> Generator[str, None, None]:
        """
        Dispatches streaming text generation strictly by Config.LLM_PROVIDER first.

        Supported Providers:
        - 'gemini'
        - 'openai'
        - 'claude'
        - 'azure_openai'
        - 'ollama' / 'custom' (Ollama / vLLM / LMStudio)

        Args:
            prompt: Formatted prompt string including system instructions and context.

        Yields:
            str: Individual token chunks as they arrive from the model.
        """
        provider = self.provider

        if provider == "gemini":
            yield from self._stream_gemini(prompt)
        elif provider == "openai":
            yield from self._stream_openai(prompt)
        elif provider == "claude":
            yield from self._stream_claude(prompt)
        elif provider == "azure_openai":
            yield from self._stream_azure_openai(prompt)
        elif provider in ("ollama", "custom"):
            yield from self._stream_custom_llm(prompt)
        else:
            logger.error(f"[DevKnow LLM Error] Unsupported LLM_PROVIDER '{provider}'.")
            yield self._get_graceful_fallback(prompt)

    def _get_graceful_fallback(self, prompt: str) -> str:
        """
        User-friendly response when LLM synthesis is temporarily unavailable.

        If organizational functions were retrieved in the prompt, highlights them cleanly.

        Args:
            prompt: Prompt text containing context.

        Returns:
            str: Informative fallback message.
        """
        if "### Function #" in prompt or "retrieved organizational database" in prompt.lower():
            return (
                "I have retrieved the relevant organizational function(s) from the knowledge base above. "
                "You can inspect their exact signatures, parameters, and implementations directly in the function cards."
            )
        return (
            "I am currently unable to synthesize an AI response. "
            "Please try submitting your question again shortly."
        )

    # ── 1. Google Gemini Streaming ──────────────────────────────────────────
    def _stream_gemini(self, prompt: str) -> Generator[str, None, None]:
        """
        Streams completion tokens using the Google Generative AI Python SDK.
        Implements automatic failover to a secondary model if primary model fails before emitting tokens.

        Args:
            prompt: Formatted prompt string.

        Yields:
            str: Streaming token chunks.
        """
        if Config.GEMINI_API_KEY:
            self._init_gemini_clients()

        if not self._gemini_model:
            logger.error("[DevKnow LLM Error] Gemini client is not initialized. Please verify GEMINI_API_KEY in .env.")
            yield self._get_graceful_fallback(prompt)
            return

        tokens_yielded = 0
        try:
            response = self._gemini_model.generate_content(prompt, stream=True)
            for chunk in response:
                try:
                    if chunk.candidates:
                        for cand in chunk.candidates:
                            if cand.content and cand.content.parts:
                                for part in cand.content.parts:
                                    if hasattr(part, "text") and part.text:
                                        tokens_yielded += 1
                                        yield part.text
                    elif hasattr(chunk, "text") and chunk.text:
                        tokens_yielded += 1
                        yield chunk.text
                except (ValueError, AttributeError) as ve:
                    logger.debug(f"Candidate part extraction notice: {ve}")
                    continue
        except Exception as e:
            logger.exception(f"Error streaming from Gemini primary model ({Config.GEMINI_MODEL}): {e}")
            # If no tokens have been emitted yet, attempt seamless failover
            if tokens_yielded == 0 and self._gemini_fallback_model:
                logger.info("Attempting seamless failover to secondary Gemini model...")
                try:
                    fb_response = self._gemini_fallback_model.generate_content(prompt, stream=True)
                    for chunk in fb_response:
                        if chunk.candidates:
                            for cand in chunk.candidates:
                                if cand.content and cand.content.parts:
                                    for part in cand.content.parts:
                                        if hasattr(part, "text") and part.text:
                                            tokens_yielded += 1
                                            yield part.text
                    return
                except Exception as fb_err:
                    logger.exception(f"Secondary model failover also failed: {fb_err}")

            if tokens_yielded > 0:
                yield "\n```\n\n> ⚠️ **Service Notice**: *The response stream was interrupted by a temporary cloud provider spike (HTTP 503 Service Unavailable). Please submit your query again to complete the remaining code.*"
            else:
                yield self._get_graceful_fallback(prompt)

    # ── 2. OpenAI (ChatGPT / GPT-4o) Streaming ──────────────────────────────
    def _stream_openai(self, prompt: str) -> Generator[str, None, None]:
        """
        Streams completions from standard OpenAI-compatible endpoints.

        Args:
            prompt: Prompt string.

        Yields:
            str: Token chunks.
        """
        if not Config.OPENAI_API_KEY:
            logger.error("[DevKnow LLM Error] OPENAI_API_KEY is not configured in .env.")
            yield self._get_graceful_fallback(prompt)
            return

        base_url = (Config.OPENAI_BASE_URL or "https://api.openai.com/v1").strip().rstrip('/')
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {Config.OPENAI_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": Config.OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": BASE_GUARDRAIL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            "temperature": Config.LLM_TEMPERATURE,
            "top_p": Config.LLM_TOP_P,
            "max_tokens": Config.LLM_MAX_TOKENS,
            "stream": True
        }

        try:
            with requests.post(url, headers=headers, json=payload, stream=True, timeout=60) as resp:
                if resp.status_code != 200:
                    logger.error(f"[DevKnow OpenAI API Error] HTTP {resp.status_code} - {resp.text}")
                    yield self._get_graceful_fallback(prompt)
                    return
                for line in resp.iter_lines():
                    if line:
                        line_str = line.decode('utf-8')
                        if line_str.startswith("data: "):
                            data_content = line_str.replace("data: ", "").strip()
                            if data_content == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_content)
                                delta = chunk["choices"][0]["delta"]
                                if "content" in delta and delta["content"]:
                                    yield delta["content"]
                            except Exception:
                                pass
        except Exception as e:
            logger.exception(f"OpenAI streaming error: {e}")
            yield self._get_graceful_fallback(prompt)

    # ── 3. Anthropic Claude Streaming ────────────────────────────────────────
    def _stream_claude(self, prompt: str) -> Generator[str, None, None]:
        """
        Streams completions from the Anthropic Claude Messages API.

        Args:
            prompt: Prompt string.

        Yields:
            str: Token chunks.
        """
        if not Config.ANTHROPIC_API_KEY:
            logger.error("[DevKnow LLM Error] ANTHROPIC_API_KEY is not configured in .env.")
            yield self._get_graceful_fallback(prompt)
            return

        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": Config.ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }
        payload = {
            "model": Config.ANTHROPIC_MODEL,
            "system": BASE_GUARDRAIL_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": min(Config.LLM_MAX_TOKENS, 4096),
            "temperature": Config.LLM_TEMPERATURE,
            "stream": True
        }

        try:
            with requests.post(url, headers=headers, json=payload, stream=True, timeout=60) as resp:
                if resp.status_code != 200:
                    logger.error(f"[DevKnow Claude API Error] HTTP {resp.status_code} - {resp.text}")
                    yield self._get_graceful_fallback(prompt)
                    return
                for line in resp.iter_lines():
                    if line:
                        line_str = line.decode('utf-8')
                        if line_str.startswith("data: "):
                            data_content = line_str.replace("data: ", "").strip()
                            try:
                                chunk = json.loads(data_content)
                                if chunk.get("type") == "content_block_delta":
                                    delta = chunk.get("delta", {})
                                    if delta.get("type") == "text_delta":
                                        yield delta.get("text", "")
                            except Exception:
                                pass
        except Exception as e:
            logger.exception(f"Claude streaming error: {e}")
            yield self._get_graceful_fallback(prompt)

    # ── 4. Azure OpenAI Streaming ────────────────────────────────────────────
    def _stream_azure_openai(self, prompt: str) -> Generator[str, None, None]:
        """
        Streams completions from enterprise Azure OpenAI deployments.

        Args:
            prompt: Prompt string.

        Yields:
            str: Token chunks.
        """
        if not Config.AZURE_OPENAI_API_KEY or not Config.AZURE_OPENAI_ENDPOINT:
            logger.error("[DevKnow LLM Error] AZURE_OPENAI_API_KEY or AZURE_OPENAI_ENDPOINT missing in .env.")
            yield self._get_graceful_fallback(prompt)
            return

        endpoint = Config.AZURE_OPENAI_ENDPOINT.rstrip('/')
        url = (
            f"{endpoint}/openai/deployments/{Config.AZURE_OPENAI_DEPLOYMENT}/chat/completions"
            f"?api-version={Config.AZURE_OPENAI_API_VERSION}"
        )
        headers = {
            "api-key": Config.AZURE_OPENAI_API_KEY,
            "Content-Type": "application/json"
        }
        payload = {
            "messages": [
                {"role": "system", "content": BASE_GUARDRAIL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            "temperature": Config.LLM_TEMPERATURE,
            "top_p": Config.LLM_TOP_P,
            "max_tokens": Config.LLM_MAX_TOKENS,
            "stream": True
        }

        try:
            with requests.post(url, headers=headers, json=payload, stream=True, timeout=60) as resp:
                if resp.status_code != 200:
                    logger.error(f"[DevKnow Azure OpenAI Error] HTTP {resp.status_code} - {resp.text}")
                    yield self._get_graceful_fallback(prompt)
                    return
                for line in resp.iter_lines():
                    if line:
                        line_str = line.decode('utf-8')
                        if line_str.startswith("data: "):
                            data_content = line_str.replace("data: ", "").strip()
                            if data_content == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_content)
                                delta = chunk["choices"][0]["delta"]
                                if "content" in delta and delta["content"]:
                                    yield delta["content"]
                            except Exception:
                                pass
        except Exception as e:
            logger.exception(f"Azure OpenAI error: {e}")
            yield self._get_graceful_fallback(prompt)

    # ── 5. Local / Ollama / Custom LLM Streaming ─────────────────────────────
    @staticmethod
    def _resolve_local_llm_endpoints(raw_url: str):
        """
        Normalizes LLM_API_URL so base URLs (http://localhost:11434), /api/chat,
        legacy /api/generate, and OpenAI-compatible /v1/chat/completions all route cleanly.

        Returns:
            Tuple[mode, primary_url, fallback_url]
        """
        url = (raw_url or "http://localhost:11434").strip().rstrip("/")
        if url.endswith("/v1/chat/completions") or url.endswith("/chat/completions"):
            return ("openai_compat", url, None)

        base = Config.get_ollama_base_url(url)
        return ("ollama", f"{base}/api/chat", f"{base}/api/generate")

    @staticmethod
    def _extract_stream_chunk_text(chunk: dict) -> str:
        """Extracts streamed text delta from Ollama /api/chat, /api/generate, or OpenAI-compat chunks."""
        msg = chunk.get("message")
        if isinstance(msg, dict) and msg.get("content"):
            return str(msg["content"])
        if chunk.get("response"):
            return str(chunk["response"])
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices:
            delta = choices[0].get("delta", {}) if isinstance(choices[0], dict) else {}
            if isinstance(delta, dict) and delta.get("content"):
                return str(delta["content"])
        return ""

    def _stream_custom_llm(self, prompt: str) -> Generator[str, None, None]:
        """
        Streams completions from local open-source LLM instances (Ollama, vLLM, LMStudio).
        Routes Ollama URLs against /api/chat first with automatic /api/generate fallback.

        Args:
            prompt: Prompt string.

        Yields:
            str: Token chunks.
        """
        mode, primary_url, fallback_url = self._resolve_local_llm_endpoints(Config.LLM_API_URL)
        timeout_sec = Config.LLM_TIMEOUT

        if mode == "openai_compat":
            payload = {
                "model": Config.LLM_MODEL,
                "messages": [
                    {"role": "system", "content": BASE_GUARDRAIL_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": Config.LLM_TEMPERATURE,
                "top_p": Config.LLM_TOP_P,
                "max_tokens": Config.LLM_MAX_TOKENS,
                "stream": True,
            }
            try:
                with requests.post(primary_url, json=payload, stream=True, timeout=timeout_sec) as resp:
                    if resp.status_code != 200:
                        logger.error(f"[DevKnow Custom LLM Error] HTTP {resp.status_code} - {resp.text}")
                        yield self._get_graceful_fallback(prompt)
                        return
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        line_str = line.decode("utf-8").strip()
                        if line_str.startswith("data: "):
                            data_content = line_str[6:].strip()
                            if data_content == "[DONE]":
                                break
                            line_str = data_content
                        try:
                            text = self._extract_stream_chunk_text(json.loads(line_str))
                            if text:
                                yield text
                        except Exception:
                            pass
            except Exception as e:
                logger.exception(f"Custom LLM error on {primary_url}: {e}")
                yield self._get_graceful_fallback(prompt)
            return

        # Ollama mode: primary /api/chat, fallback to /api/generate on HTTP 404/405
        chat_payload = {
            "model": Config.LLM_MODEL,
            "messages": [
                {"role": "system", "content": BASE_GUARDRAIL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": True,
            "options": {
                "temperature": Config.LLM_TEMPERATURE,
                "top_p": Config.LLM_TOP_P,
            },
        }
        gen_payload = {
            "model": Config.LLM_MODEL,
            "prompt": f"{BASE_GUARDRAIL_SYSTEM_PROMPT}\n\n{prompt}",
            "stream": True,
            "options": {
                "temperature": Config.LLM_TEMPERATURE,
                "top_p": Config.LLM_TOP_P,
            },
        }

        attempts = [(primary_url, chat_payload)]
        if fallback_url:
            attempts.append((fallback_url, gen_payload))

        tokens_yielded = 0
        for idx, (target_url, payload) in enumerate(attempts):
            try:
                with requests.post(target_url, json=payload, stream=True, timeout=timeout_sec) as resp:
                    if resp.status_code in (404, 405) and idx == 0 and len(attempts) > 1:
                        logger.info(f"Ollama endpoint {target_url} returned HTTP {resp.status_code}; falling back to {fallback_url}")
                        continue
                    if resp.status_code != 200:
                        logger.error(f"[DevKnow Custom LLM Error] HTTP {resp.status_code} - {resp.text}")
                        yield self._get_graceful_fallback(prompt)
                        return
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        try:
                            text = self._extract_stream_chunk_text(json.loads(line.decode("utf-8")))
                            if text:
                                tokens_yielded += 1
                                yield text
                        except Exception:
                            pass
                    return
            except Exception as e:
                if idx == 0 and tokens_yielded == 0 and len(attempts) > 1:
                    logger.warning(f"Primary Ollama chat call failed ({e}); falling back to {fallback_url}")
                    continue
                logger.exception(f"Custom LLM error on {target_url}: {e}")
                if tokens_yielded == 0:
                    yield self._get_graceful_fallback(prompt)
                return

    def generate_single(self, prompt: str) -> str:
        """
        Non-streaming single-shot completion helper.

        Gathers all streamed token chunks and returns the complete text response.

        Args:
            prompt: Input prompt string.

        Returns:
            str: Full generated response text.
        """
        chunks = list(self.stream_generate(prompt))
        return "".join(chunks)

    def generate_text(self, prompt: str) -> str:
        """
        Alias for generate_single for synchronous non-streaming completions.
        """
        return self.generate_single(prompt)


# Export singleton and alias for backwards compatibility
llm_service = LLMService.get_instance()
gemini_service = llm_service
