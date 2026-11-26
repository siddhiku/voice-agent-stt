"""Zero-budget real-time Hinglish voice agent for technical customer support.

Phase 1 (this package's ``data`` / ``train`` / ``eval`` / ``export`` submodules)
fine-tunes ``openai/whisper-large-v3-turbo`` with LoRA on a single 16GB T4.
Phase 2 (``pipeline``, added later) serves it through Pipecat.
"""

__version__ = "0.1.0"
