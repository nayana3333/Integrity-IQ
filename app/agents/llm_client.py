"""Thin, swappable client around IBM Granite.

Three backends, chosen by ``GRANITE_BACKEND`` so the project runs on IBM
watsonx.ai (the mandated production path), fully offline, and on tiny hosts:

* ``watsonx``  - IBM watsonx.ai hosted Granite (IBM Cloud Lite);
* ``local``    - a small Granite Instruct checkpoint via ``transformers``
                 (needs PyTorch and a multi-GB download; dev machines only);
* ``template`` - no LLM: the explanation agent renders a deterministic,
                 evidence-cited report from the detection results.

``auto`` (the default) uses watsonx when credentials are present and the
template otherwise - it never tries to pull a multi-GB local model on its own.

Callers only ever see ``GraniteClient.generate(prompt)``; they neither know
nor care which backend is active.
"""

from __future__ import annotations

import functools
import logging

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class GraniteClient:
    def __init__(self, settings: Settings | None = None, backend: str | None = None):
        self._settings = settings or get_settings()
        requested = backend or self._settings.granite_backend
        if requested == "auto":
            requested = "watsonx" if self._settings.has_watsonx_credentials else "template"
        self.backend = requested

    @property
    def uses_llm(self) -> bool:
        return self.backend != "template"

    def generate(self, prompt: str, max_new_tokens: int = 400, temperature: float = 0.2) -> str:
        if self.backend == "watsonx":
            return self._generate_watsonx(prompt, max_new_tokens, temperature)
        if self.backend == "local":
            return self._generate_local(prompt, max_new_tokens, temperature)
        raise RuntimeError("The 'template' backend has no LLM; use ExplanationAgent's template path.")

    # -- watsonx.ai (IBM Cloud Lite) --------------------------------------
    def _generate_watsonx(self, prompt: str, max_new_tokens: int, temperature: float) -> str:
        s = self._settings
        if not s.has_watsonx_credentials:
            raise RuntimeError("WATSONX_API_KEY / WATSONX_PROJECT_ID are not set.")
        model = _watsonx_model(s.watsonx_api_key, s.watsonx_project_id, s.watsonx_url, s.granite_model_id)
        response = model.generate_text(
            prompt=prompt,
            params={
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "decoding_method": "greedy" if temperature == 0 else "sample",
            },
        )
        return response.strip()

    # -- local Granite checkpoint (dev / offline demo) ---------------------
    def _generate_local(self, prompt: str, max_new_tokens: int, temperature: float) -> str:
        import torch

        tokenizer, model = _local_granite_model(self._settings.local_granite_model)
        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], return_tensors="pt", add_generation_prompt=True
        )
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 0.01),
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(output[0][input_ids.shape[-1] :], skip_special_tokens=True).strip()


@functools.lru_cache(maxsize=1)
def _watsonx_model(api_key: str, project_id: str, url: str, model_id: str):
    from ibm_watsonx_ai import Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference

    return ModelInference(
        model_id=model_id,
        credentials=Credentials(api_key=api_key, url=url),
        project_id=project_id,
    )


@functools.lru_cache(maxsize=1)
def _local_granite_model(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model
