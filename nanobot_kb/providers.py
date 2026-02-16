"""LLM and embedding function factories for LightRAG compatibility."""

from __future__ import annotations

from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc


def make_llm_func(model: str, api_key: str, api_base: str | None = None):
    """Create a LightRAG-compatible LLM function.

    Uses openai_complete_if_cache which routes through api_base,
    supporting any OpenAI-compatible endpoint.
    """

    async def llm_func(
        prompt, system_prompt=None, history_messages=[], **kwargs
    ) -> str:
        return await openai_complete_if_cache(
            model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=api_key,
            base_url=api_base or None,
            **kwargs,
        )

    return llm_func


def make_vision_func(model: str, api_key: str, api_base: str | None = None):
    """Create a LightRAG-compatible vision LLM function.

    Handles three input formats:
    1. messages list (multimodal VLM enhanced query)
    2. image_data (single image analysis)
    3. text-only fallback
    """

    async def vision_func(
        prompt,
        system_prompt=None,
        history_messages=[],
        image_data=None,
        messages=None,
        **kwargs,
    ) -> str:
        if messages:
            return await openai_complete_if_cache(
                model,
                "",
                system_prompt=None,
                history_messages=[],
                messages=messages,
                api_key=api_key,
                base_url=api_base or None,
                **kwargs,
            )
        elif image_data:
            msg_list = []
            if system_prompt:
                msg_list.append({"role": "system", "content": system_prompt})
            msg_list.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_data}"
                            },
                        },
                    ],
                }
            )
            return await openai_complete_if_cache(
                model,
                "",
                system_prompt=None,
                history_messages=[],
                messages=msg_list,
                api_key=api_key,
                base_url=api_base or None,
                **kwargs,
            )
        else:
            return await openai_complete_if_cache(
                model,
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key=api_key,
                base_url=api_base or None,
                **kwargs,
            )

    return vision_func


def make_embedding_func(
    model: str,
    api_key: str,
    api_base: str | None = None,
    dim: int = 3072,
    max_tokens: int = 8192,
) -> EmbeddingFunc:
    """Create a LightRAG-compatible embedding function."""
    return EmbeddingFunc(
        embedding_dim=dim,
        max_token_size=max_tokens,
        func=lambda texts: openai_embed(
            texts,
            model=model,
            api_key=api_key,
            base_url=api_base or None,
        ),
    )
