"""Rum-Sommelier: a RAG over RumX tasting notes and forum threads."""
from dotenv import load_dotenv

# Load .env before any submodule imports Hugging Face or an LLM client, so settings like
# HF_HUB_OFFLINE or API keys are already in the environment when those libraries read it.
load_dotenv()
