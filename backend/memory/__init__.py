"""Memory system — three-tier learning.

Note: We deliberately do NOT eager-import submodules here to avoid
circular import issues. Import directly from submodules:

    from backend.memory.coordinator import MemoryCoordinator
    from backend.memory.pattern_cache import PatternCache
    # etc.
"""
