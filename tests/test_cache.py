import orbital


def test_changed_source_never_runs_old_compiled_code(tmp_path, monkeypatch):
    package, root = tmp_path / "pkg", tmp_path / "cache"
    package.mkdir()
    (package / "caller.py").write_text("@njit\ndef f(): return g()")
    (package / "callee.py").write_text("@njit\ndef g(): return 1")
    monkeypatch.setattr(orbital, "__file__", str(package / "__init__.py"))
    before = orbital._compiled_cache(root)
    assert orbital._compiled_cache(root) == before
    (package / "callee.py").write_text("@njit\ndef g(): return 2")
    assert orbital._compiled_cache(root) != before
    for k in range(5):
        (package / "callee.py").write_text(f"@njit\ndef g(): return {k + 3}")
        last = orbital._compiled_cache(root)
    assert last.exists() and len(list(root.iterdir())) == 3
