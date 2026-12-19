from documind.config import Settings


def llm_cost_usd(settings: Settings, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated cost from per-million-token prices in settings (0 for a local model)."""
    return (
        prompt_tokens * settings.llm_price_input_per_mtok
        + completion_tokens * settings.llm_price_output_per_mtok
    ) / 1_000_000
