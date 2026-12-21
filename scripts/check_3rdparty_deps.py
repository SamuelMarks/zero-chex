"""Pre-commit hook to check for disallowed 3rd-party dependencies, banned typing/dunder constructs, and docstrings."""

from __future__ import annotations

import ast
import glob
import importlib
import os
import re
import sys
import types
from collections.abc import Callable, Iterable, Mapping

ALLOWED_3RD_PARTY_SRC: frozenset[str] = frozenset(
    {
        "typing_extensions",
        "ml_switcheroo_types",
        "ml_switcheroo_ir",
        "ml_switcheroo_compiler",
        "zero_chex",
        "zero_jax",
    }
)
ALLOWED_3RD_PARTY_TESTS: frozenset[str] = ALLOWED_3RD_PARTY_SRC | frozenset(
    {
        "ml_ecosystem_snapshots",
        "pydantic",
        "pytest",
        "scripts",
    }
)
BANNED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "cast",
        "getattr",
        "setattr",
        "hasattr",
        "delattr",
        "vars",
        "dir",
        "eval",
        "exec",
        "globals",
        "locals",
    }
)
BANNED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__dict__",
        "__class__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__array__",
        "__jax_array__",
        "__add__",
        "__sub__",
        "__mul__",
        "__truediv__",
        "__get__",
    }
)
BANNED_TYPE_NAMES: frozenset[str] = frozenset({"Any", "object", "TYPE_CHECKING"})
FORBIDDEN_PACKAGES_EVERYWHERE: frozenset[str] = frozenset(
    {
        "zero_orbax",
        "zero_optax",
        "zero_grain",
        "zero_flax",
        "ml_switcheroo",
    }
)

STDLIB_MODULES: frozenset[str] = frozenset(sys.builtin_module_names) | sys.stdlib_module_names | {"__future__"}


def _is_overload_node(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Check whether a function AST node is decorated with @overload.

    Args:
        node: FunctionDef or AsyncFunctionDef AST node.

    Returns:
        True if decorated with @overload.
    """
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
    return False


def _check_docstring(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Module,
    filepath: str,
    kind: str,
) -> bool:
    """Verify that a module, class, or function node has a complete docstring.

    Args:
        node: AST node to inspect.
        filepath: File path for diagnostic reporting.
        kind: Description of the node kind.

    Returns:
        True if docstring is present and documents all parameters.
    """
    doc = ast.get_docstring(node)
    if not doc or not doc.strip():
        return False
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        params: list[str] = [
            arg_node.arg
            for arg_node in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            if arg_node.arg not in ("self", "cls")
        ]
        if node.args.vararg is not None:
            params.append(node.args.vararg.arg)
        if node.args.kwarg is not None:
            params.append(node.args.kwarg.arg)
        for p_name in params:
            pat = re.compile(rf"(^|\s|\*){re.escape(p_name)}\s*:")
            if not pat.search(doc):
                return False
    _ = kind
    return True


def check_file(filepath: str, is_test_or_script: bool = False) -> bool:
    """Validate imports, banned typing/reflection constructs, and docstrings in a single Python file.

    Args:
        filepath: Path to the Python file to check.
        is_test_or_script: Whether the file is in tests/ or scripts/.

    Returns:
        True if the file passes all checks, False otherwise.
    """
    with open(filepath, encoding="utf-8") as file_handle:
        content = file_handle.read()

    if re.search(r"#\s*type:\s*ignore", content):
        return False
    if re.search(r"#\s*pragma:\s*no\s*cover", content):
        return False
    if re.search(r"#\s*noqa\b", content):
        return False

    tree = ast.parse(content, filename=filepath)
    allowed_3rd = ALLOWED_3RD_PARTY_TESTS if is_test_or_script else ALLOWED_3RD_PARTY_SRC
    allowed = STDLIB_MODULES | allowed_3rd

    if not _check_docstring(tree, filepath, "Module"):
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            if not _check_docstring(node, filepath, f"Class '{node.name}'"):
                return False
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not _is_overload_node(node) and not _check_docstring(node, filepath, f"Function '{node.name}'"):
                return False
        elif isinstance(node, ast.Import):
            for alias in node.names:
                base_mod = alias.name.split(".")[0]
                if base_mod not in allowed:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                base_mod = node.module.split(".")[0]
                if base_mod not in allowed:
                    return False
            for alias in node.names:
                if alias.name in BANNED_TYPE_NAMES or alias.name in BANNED_CALL_NAMES:
                    return False
        elif isinstance(node, ast.Name):
            if node.id in BANNED_TYPE_NAMES:
                return False
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALL_NAMES:
                return False
        elif isinstance(node, ast.Attribute):
            if (
                node.attr in BANNED_DUNDER_ATTRS
                or node.attr in ("Any", "TYPE_CHECKING")
                or node.attr in BANNED_CALL_NAMES
            ):
                return False

    return True


def collect_python_files(files: list[str] | None = None) -> list[str]:
    """Collect Python files to check from explicit paths or default src/tests/scripts directories.

    Args:
        files: Optional explicit list of file paths.

    Returns:
        Sorted list of Python file paths.
    """
    if files:
        return [f for f in files if f.endswith(".py")]
    collected: list[str] = []
    for root_dir in ("src", "tests", "scripts"):
        collected.extend(sorted(glob.glob(os.path.join(root_dir, "**", "*.py"), recursive=True)))
    return collected


def verify_runtime_import_closure(
    packages: Iterable[str] = ALLOWED_3RD_PARTY_SRC,
    importer: Callable[[str], types.ModuleType] = importlib.import_module,
    loaded_modules: Mapping[str, types.ModuleType | None] | None = None,
) -> list[str]:
    """Eagerly import runtime packages and verify zero missing or forbidden transitive modules.

    Args:
        packages: Allowed runtime package names to import and verify.
        importer: Module import callable (defaults to ``importlib.import_module``).
        loaded_modules: Optional module registry mapping to inspect instead of ``sys.modules``.

    Returns:
        List of human-readable runtime closure violation messages.
    """
    violations: list[str] = []
    for pkg_name in sorted(packages):
        try:
            importer(pkg_name)
        except ImportError as exc:
            violations.append(f"Runtime import closure failure for '{pkg_name}': {exc}")

    active_modules: Mapping[str, types.ModuleType | None] = sys.modules if loaded_modules is None else loaded_modules
    forbidden_loaded: set[str] = set()
    for mod_name, mod_obj in active_modules.items():
        if mod_obj is None:
            continue
        top_pkg = mod_name.split(".", 1)[0]
        if top_pkg in FORBIDDEN_PACKAGES_EVERYWHERE:
            forbidden_loaded.add(top_pkg)
    for forbidden_pkg in sorted(forbidden_loaded):
        violations.append(f"Forbidden transitive runtime module loaded: '{forbidden_pkg}'")
    return violations


def main(
    argv: list[str] | None = None,
    runtime_closure_checker: Callable[[], list[str]] = verify_runtime_import_closure,
) -> None:
    """Run dependency, typing, docstring, and optional runtime closure checks across target files.

    Args:
        argv: Optional command-line argument list.
        runtime_closure_checker: Zero-argument callable returning runtime import closure violations.
    """
    raw_args = list(argv if argv is not None else sys.argv[1:])
    verify_closure = "--verify-runtime-closure" in raw_args
    file_args = [arg for arg in raw_args if arg != "--verify-runtime-closure"]
    files = collect_python_files(file_args)
    abs_src = os.path.abspath("src")
    for filepath in files:
        abs_fp = os.path.abspath(filepath)
        in_src = os.path.commonpath([abs_fp, abs_src]) == abs_src
        assert check_file(filepath, is_test_or_script=not in_src), f"Check failed for {filepath}"
    if verify_closure:
        closure_errors = runtime_closure_checker()
        assert not closure_errors, "; ".join(closure_errors)


if __name__ == "__main__":
    main()
