"""Which cloud models the app offers.

config.MODEL_CHOICES is a short, hand-picked list per provider. Providers retire models from
time to time, so the list is checked against what the provider currently serves for your key.
Models that are gone are left out; if none is left, the newest models of the same family are
offered instead. Without a key or connection, the hand-picked list is used as it is.
"""
import re

from . import config

# What counts as "the same family" if all hand-picked models were retired:
# small chat models that suit a sommelier, not image, audio or embedding models.
FAMILIES = {
    "anthropic": r"claude-(haiku|sonnet)-[\d-]+",
    "openai": r"gpt-[\d.]+-(mini|nano)",
    "gemini": r"gemini-[\d.]+-flash(-lite)?",
}


TIMEOUT = 5  # seconds; without an answer the sidebar shows the hand-picked list


def served_models(provider: str, api_key: str | None) -> set[str] | None:
    """Model ids the provider serves for this key, or None if that cannot be found out."""
    try:
        if provider == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=api_key, max_retries=0, timeout=TIMEOUT)
            return {m.id for m in client.models.list()}
        if provider == "openai":
            import openai
            client = openai.OpenAI(api_key=api_key, max_retries=0, timeout=TIMEOUT)
            return {m.id for m in client.models.list()}
        if provider == "gemini":
            from google import genai
            from google.genai import types
            options = types.HttpOptions(timeout=TIMEOUT * 1000,  # milliseconds
                                        retry_options=types.HttpRetryOptions(attempts=1))
            client = genai.Client(api_key=api_key, http_options=options)
            return {m.name.removeprefix("models/") for m in client.models.list()}
    except Exception:  # no key, wrong key, no connection: fall back to the hand-picked list
        return None
    return None


def _is_served(model: str, served: set[str]) -> bool:
    # some providers list dated snapshots ("...-20261015") next to or instead of the alias;
    # "@low" is our thinking level, not part of the name
    model = model.partition("@")[0]
    return model in served or any(s.startswith(model + "-20") for s in served)


def _usable(provider: str, model: str) -> bool:
    """Whether the installed LlamaIndex package knows the model. The OpenAI and Anthropic
    packages look up each model's context size in a built-in table and refuse models that
    came out after their release; a newer model then needs a package update first."""
    try:
        if provider == "anthropic":
            from llama_index.llms.anthropic.utils import anthropic_modelname_to_contextsize
            anthropic_modelname_to_contextsize(model)
        elif provider == "openai":
            from llama_index.llms.openai.utils import openai_modelname_to_contextsize
            openai_modelname_to_contextsize(model)
    except ValueError:
        return False
    return True


def _newest_cheapest_first(model_id: str) -> tuple[list[int], bool]:
    version = [int(n) for n in re.findall(r"\d+", model_id)]
    small = any(w in model_id for w in ("lite", "nano", "haiku"))
    return version, small


def model_choices(provider: str, api_key: str | None = None) -> list[str]:
    """Hand-picked models that the provider still serves (cheapest first)."""
    wanted = list(config.MODEL_CHOICES[provider])
    served = served_models(provider, api_key)
    if served is None:
        return wanted
    available = [m for m in wanted if _is_served(m, served)]
    if available:
        return available
    family = re.compile(FAMILIES[provider])
    newest = sorted((m for m in served if family.fullmatch(m) and _usable(provider, m)),
                    key=_newest_cheapest_first, reverse=True)
    return newest[:4]
