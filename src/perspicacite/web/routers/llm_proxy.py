"""Raw-LLM proxy endpoint.

Lets external clients (e.g. Scriptorium) use Perspicacité as an
LLM gateway. **No RAG, no KB awareness** — just credentials routing
+ the existing stage-tiering rules.

Added 2026-05-15 per Scriptorium-v0.13 integration feedback.
"""
from __future__ import annotations

from typing import Any, AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
import structlog

router = APIRouter(prefix="/api/llm", tags=["llm-proxy"])
logger = structlog.get_logger("perspicacite.web.llm_proxy")


class LLMProxyRequest(BaseModel):
    prompt: str = Field(..., description="Raw prompt to send to the LLM")
    model: str | None = Field(
        default=None,
        description="Override model. Defaults to the config's default model.",
    )
    max_tokens: int = Field(default=2048, ge=1, le=32000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stage: str | None = Field(
        default=None,
        description="Stage-tiering hint passed through to the LLM client.",
    )


@router.post("/proxy", response_model=None)
async def llm_proxy(request: LLMProxyRequest, http_request: Request) -> Response:
    """Stream the model's response as text/plain chunks.

    No RAG, no KB. The endpoint exists so that clients with their own
    retrieval logic can use Perspicacité's API keys + provider config.

    Upstream errors (LiteLLM and provider exceptions quote request URLs,
    headers and sometimes the key) never reach the client or the log
    unredacted: a failure before the first chunk is a 502 JSON body, a
    failure mid-stream ends the stream with a one-line error marker, and
    both carry ``credentials.redact()``-ed text.
    """
    stream = _call_llm_streaming(
        prompt=request.prompt,
        model=request.model,
        stage=request.stage,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
    )
    try:
        first = await anext(stream)
    except StopAsyncIteration:
        first = None
    except Exception as exc:
        error = _upstream_error(exc)
        return JSONResponse(status_code=502, content={"success": False, "error": error})

    async def gen() -> AsyncIterator[bytes]:
        if first is not None:
            yield _encode(first)
        try:
            async for chunk in stream:
                yield _encode(chunk)
        except Exception as exc:
            yield f"\n[llm_proxy error: {_upstream_error(exc)}]\n".encode()

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")


def _encode(chunk: str | bytes) -> bytes:
    return chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")


def _upstream_error(exc: BaseException) -> str:
    """Log an upstream LLM failure and return its redacted text for the client."""
    from perspicacite.config.credentials import redact

    error = redact(f"{type(exc).__name__}: {exc}")
    logger.warning("llm_proxy_upstream_error", error=error, error_type=type(exc).__name__)
    return error


def _server_config() -> Any:
    """The config the server was started with.

    A path-less ``load_config()`` would read ./config.yml (or
    PERSPICACITE_CONFIG_PATH) rather than the ``-c`` file, and would replace
    the active credentials config. Prefer the AppState config, then the
    active one; load only when neither exists (router used standalone).
    """
    from perspicacite.config.credentials import get_active_config
    from perspicacite.web.state import app_state

    config = getattr(app_state, "config", None) or get_active_config()
    if config is None:
        from perspicacite.config.loader import load_config

        config = load_config()
    return config


async def _call_llm_streaming(
    *,
    prompt: str,
    model: str | None,
    stage: str | None,
    max_tokens: int,
    temperature: float,
) -> AsyncIterator[str]:
    """Resolve the LLM client and stream chunks. No retrieval — pure
    pass-through. Kept as a module-level helper so tests can monkey-patch it.
    """
    from perspicacite.llm.client import AsyncLLMClient

    config = _server_config()
    llm_client = AsyncLLMClient(config=config.llm)

    resolved_model = model or config.llm.default_model
    messages = [{"role": "user", "content": prompt}]

    kwargs = {}
    if stage:
        kwargs["stage"] = stage

    logger.info(
        "llm_proxy_stream_start",
        model=resolved_model,
        stage=stage,
        prompt_chars=len(prompt),
    )

    async for chunk in llm_client.stream(
        messages=messages,
        model=resolved_model,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs,
    ):
        yield chunk
