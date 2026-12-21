# API Compliance Declaration

This framework is a compliance-focused pure-Python implementation of the `google-deepmind/chex` API surface, built on `ml-switcheroo-types` (`v0.0.2`), `ml-switcheroo-ir` (`v0.0.12`), and `ml-switcheroo-compiler` (`v0.0.7`) algebraic types, contracts, and protocols, and verified against `ml-ecosystem-snapshots` (`v0.0.11`).

- **100% Documentation Coverage**: Maintained across `src/`, `tests/`, and `scripts/` via `interrogate`, Ruff `D` rules, and `scripts/check_docstrings.py`.
- **100% Test Coverage**: Maintained (100% function, line, and branch coverage) across all modules in `src/zero_chex/` and `scripts/`.
- **Haskell-Inspired Strong Typing**: Maintained (`mypy --strict`, explicit annotations, closed `ZeroChexDomainError` ADTs, validated Tier-0 `NewType` smart constructors, `CheckedIso` / `FrontendDialectContract` / `Codec` / `Monoid` / `ProvenGraph` witnesses, and zero `Any`, `object`, `cast`, `getattr`/`setattr`, `TYPE_CHECKING`, `# noqa` in `src/`, or `# type: ignore`).
- **Minimal Runtime Dependencies**: Maintained (only standard library, `ml-switcheroo-types` `v0.0.2`, `ml-switcheroo-ir` `v0.0.12`, `ml-switcheroo-compiler` `v0.0.7`, and `zero-jax` `v0.12.1`; `ml-ecosystem-snapshots` `v0.0.11` and `pydantic` are strictly test/CI-scoped, while `ml-switcheroo`, `zero-orbax`, `zero-optax`, `zero-grain`, and `zero-flax` are completely omitted).

## Test Suite Structure & Parity
All 95+ public APIs and IR schemas in `CHEX_TODO.md`, `SEMANTIC_PLAN.md`, and `ml-ecosystem-snapshots` `v0.0.11` (`chex_v0.1.92.json`, `catalogs/chex_ops.json`, and `CANONICAL_CHEX_OPS`) are verified by the unit and integration test suite under `tests/` (`test_algebraic_typing.py`, `test_basic.py`, `test_chex.py`, `test_classes.py`, `test_misc.py`, `test_scalar.py`, `test_tensors.py`, `test_trees.py`, `test_types.py`), achieving 1-to-1 signature and behavioral parity with upstream `chex`.
