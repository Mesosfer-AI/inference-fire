"""Enforce lfm3-infer 1-function-1-file, comment-cap, and Fire-only dependency rules."""

import ast
import io
import re
import tokenize
from pathlib import Path


def check_hygiene() -> int:
    root = Path(__file__).resolve().parent.parent
    skip_dirs = {".venv", "target", "__pycache__", ".pytest_cache"}
    forbidden_py = {"torch", "candle", "burn", "ort", "onnxruntime", "llama_cpp"}
    manifest_re = re.compile(
        r"\b(torch|candle(?:_[a-z0-9]+)?|burn|onnxruntime|ort|"
        r"llama_cpp(?:_[a-z0-9]+)?|llama-cpp|llama\.cpp)\b",
        re.IGNORECASE,
    )
    banner_re = re.compile(r"[=#*-]{5,}")
    rust_fn_re = re.compile(r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*")
    rust_import_re = re.compile(
        r"\b(?:use|extern\s+crate)\s+(?:::\s*)?"
        r"(torch|candle(?:_[A-Za-z0-9_]+)?|burn(?:_[A-Za-z0-9_]+)?|"
        r"ort(?:_[A-Za-z0-9_]+)?|onnxruntime|llama_cpp(?:_[A-Za-z0-9_]+)?)\b"
        r"|\b(torch|candle(?:_[A-Za-z0-9_]+)?|burn(?:_[A-Za-z0-9_]+)?|"
        r"ort(?:_[A-Za-z0-9_]+)?|onnxruntime|llama_cpp(?:_[A-Za-z0-9_]+)?)\s*::"
    )
    violations: list[str] = []
    checked = 0

    for manifest in (root / "rust" / "Cargo.toml", root / "python" / "pyproject.toml"):
        if not manifest.is_file():
            continue
        checked += 1
        rel = manifest.relative_to(root).as_posix()
        for lineno, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            for match in manifest_re.finditer(line):
                violations.append(
                    f"FAIL: {rel}: forbidden dependency '{match.group(1)}' on line {lineno}"
                )

    py_roots = (root / "python" / "lfm3_infer", root / "python" / "tests", root / "scripts")
    py_files = sorted(
        {
            p
            for base in py_roots
            if base.is_dir()
            for p in base.rglob("*.py")
            if p.is_file() and not (set(p.relative_to(root).parts) & skip_dirs)
        }
    )

    for path in py_files:
        checked += 1
        rel_path = path.relative_to(root)
        rel = rel_path.as_posix()
        src = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=rel)
            tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
        except (SyntaxError, IndentationError, tokenize.TokenError) as exc:
            violations.append(f"FAIL: {rel}: parse error: {exc}")
            continue

        fn_count = sum(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for node in ast.walk(tree)
        )
        max_fns = 0 if path.name == "__init__.py" or "types" in rel_path.parts else 1
        if fn_count > max_fns:
            violations.append(
                f"FAIL: {rel}: found {fn_count} def(s), maximum allowed is {max_fns}"
            )

        doc_count = 0
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                doc_count += 1
                doc_text = node.value.value
                if "\n" in doc_text or (node.end_lineno is not None and node.end_lineno > node.lineno):
                    violations.append(
                        f"FAIL: {rel}: multi-line docstring on line {node.lineno}"
                    )
                if banner_re.search(doc_text):
                    violations.append(
                        f"FAIL: {rel}: decorative banner in docstring on line {node.lineno}"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    pkg = alias.name.split(".")[0].lower()
                    if pkg in forbidden_py:
                        violations.append(
                            f"FAIL: {rel}: forbidden import '{alias.name}' on line {node.lineno}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                pkg = node.module.split(".")[0].lower()
                if pkg in forbidden_py:
                    violations.append(
                        f"FAIL: {rel}: forbidden import '{node.module}' on line {node.lineno}"
                    )

        comment_count = 0
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                comment_count += 1
                if banner_re.search(tok.string):
                    violations.append(
                        f"FAIL: {rel}: decorative banner comment on line {tok.start[0]}"
                    )

        if comment_count + doc_count > 1:
            violations.append(
                f"FAIL: {rel}: {comment_count} comment(s) + {doc_count} docstring(s) exceeds cap of 1"
            )

    rs_roots = (root / "rust" / "src", root / "rust" / "tests")
    rs_files = sorted(
        {
            p
            for base in rs_roots
            if base.is_dir()
            for p in base.rglob("*.rs")
            if p.is_file() and not (set(p.relative_to(root).parts) & skip_dirs)
        }
    )

    for path in rs_files:
        checked += 1
        rel_path = path.relative_to(root)
        rel = rel_path.as_posix()
        src = path.read_text(encoding="utf-8")
        n = len(src)
        i = 0
        stripped: list[str] = []
        comment_lines = 0
        block_comments = 0
        banner_comments = 0

        while i < n:
            ch = src[i]
            nxt = src[i + 1] if i + 1 < n else ""
            if ch == "/" and nxt == "/":
                end = src.find("\n", i + 2)
                if end == -1:
                    end = n
                comment_lines += 1
                if banner_re.search(src[i:end]):
                    banner_comments += 1
                stripped.append("\n" if end < n else " ")
                i = end + 1 if end < n else n
                continue
            if ch == "/" and nxt == "*":
                block_comments += 1
                depth = 1
                i += 2
                while i < n and depth > 0:
                    if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                        depth += 1
                        i += 2
                    elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                        depth -= 1
                        i += 2
                    else:
                        i += 1
                stripped.append(" ")
                continue
            prev_is_ident = i > 0 and (src[i - 1].isalnum() or src[i - 1] == "_")
            if not prev_is_ident and (ch == "r" or (ch in ("b", "c") and nxt == "r")):
                j = i + 2 if ch in ("b", "c") else i + 1
                hashes = 0
                while j < n and src[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and src[j] == '"':
                    delim = '"' + ("#" * hashes)
                    end = src.find(delim, j + 1)
                    i = n if end == -1 else end + len(delim)
                    stripped.append(" ")
                    continue
            if ch == '"':
                i += 1
                while i < n:
                    if src[i] == "\\":
                        i += 2
                        continue
                    if src[i] == '"':
                        i += 1
                        break
                    i += 1
                stripped.append(" ")
                continue
            if ch == "'":
                if nxt == "\\":
                    k = i + 2
                    if k < n:
                        k += 1
                    limit = min(n, i + 16)
                    while k < limit and src[k] not in ("'", "\n"):
                        k += 1
                    if k < limit and src[k] == "'":
                        i = k + 1
                        stripped.append(" ")
                        continue
                elif i + 2 < n and nxt not in ("'", "\n", "\\") and src[i + 2] == "'":
                    i += 3
                    stripped.append(" ")
                    continue
            stripped.append(ch)
            i += 1

        code = "".join(stripped)
        if block_comments > 0:
            violations.append(
                f"FAIL: {rel}: found {block_comments} forbidden block comment(s) (/* ... */)"
            )
        if banner_comments > 0:
            violations.append(
                f"FAIL: {rel}: found {banner_comments} decorative banner comment(s)"
            )
        if comment_lines > 1:
            violations.append(
                f"FAIL: {rel}: found {comment_lines} comment lines, maximum allowed is 1"
            )

        fn_count = len(rust_fn_re.findall(code))
        max_fns = 0 if path.name in ("mod.rs", "lib.rs") or "types" in rel_path.parts else 1
        if fn_count > max_fns:
            violations.append(
                f"FAIL: {rel}: found {fn_count} fn(s), maximum allowed is {max_fns}"
            )

        for match in rust_import_re.finditer(code):
            crate = match.group(1) or match.group(2)
            violations.append(f"FAIL: {rel}: forbidden crate import '{crate}'")

    for item in violations:
        print(item)
    if violations:
        return 1
    print(f"HYGIENE OK: checked {checked} files (0 violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(check_hygiene())
