"""Tests verifying nanobot core integration points."""


def test_knowledge_md_in_bootstrap_files():
    """KNOWLEDGE.md is listed in ContextBuilder.BOOTSTRAP_FILES."""
    from nanobot.agent.context import ContextBuilder

    assert "KNOWLEDGE.md" in ContextBuilder.BOOTSTRAP_FILES


def test_knowledge_base_skill_exists():
    """The knowledge-base skill SKILL.md exists in the bundled skills."""
    from pathlib import Path
    import importlib.resources

    # nanobot.skills may be a namespace package (no __init__.py)
    # Use importlib to find its location reliably
    import nanobot.skills
    pkg_paths = nanobot.skills.__path__
    found = False
    for p in pkg_paths:
        skill_file = Path(p) / "knowledge-base" / "SKILL.md"
        if skill_file.exists():
            found = True
            break
    assert found, f"Expected knowledge-base/SKILL.md in one of {list(pkg_paths)}"
