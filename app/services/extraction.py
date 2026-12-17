"""LLM extraction -> JSON parse -> Pydantic validation -> retry loop (max 2 retries)."""
import json
import logging
import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from app.prompts.templates import SYSTEM_PROMPT, build_retry_prompt, build_user_prompt
from app.schema.device import Device

load_dotenv()
logger = logging.getLogger(__name__)

MAX_RETRIES = 2


class ExtractionError(Exception):
    """LLM output still invalid after all retries."""


def _get_client() -> OpenAI:
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def extract_device(text: str) -> Device:
    client = _get_client()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(text)},
    ]
    last_error = None

    for attempt in range(MAX_RETRIES + 1):  # 1 first try + 2 retries
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or ""
        try:
            return Device.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            logger.warning("Extraction attempt %d failed validation: %s", attempt + 1, exc)
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": build_retry_prompt(str(exc))})

    raise ExtractionError(f"Invalid LLM output after {MAX_RETRIES} retries: {last_error}")
