from CMSC848N_final_project.src.router.models.base import GenerationResult, ModelClient
from CMSC848N_final_project.src.router.models.mock import MockModelClient
from CMSC848N_final_project.src.router.models.openai_compatible import OpenAICompatibleClient

__all__ = [
    "GenerationResult",
    "ModelClient",
    "MockModelClient",
    "OpenAICompatibleClient",
    "build_client",
]


def build_client(config) -> ModelClient:
    """Build the right ModelClient for a router.config.ModelConfig."""
    if config.backend == "mock":
        return MockModelClient(config)
    if config.backend == "openai_compatible":
        return OpenAICompatibleClient(config)
    raise ValueError(f"Unknown backend: {config.backend!r}")
