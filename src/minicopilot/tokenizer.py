"""Python source tokenizer for COSC 329 Mini-Copilot.

Rules:
- Drop comments and docstrings.
- Replace string contents with <STR>, numbers with <NUM>.
- Keep NEWLINE tokens (emitted as <NEWLINE>), drop INDENT/DEDENT.
- Preserve character/byte offsets into the source for AST prefix slicing.
"""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass
from typing import Iterable

STR_TOKEN = "<STR>"
NUM_TOKEN = "<NUM>"
NEWLINE_TOKEN = "<NEWLINE>"


@dataclass(frozen=True)
class TokenSpan:
    token: str
    start_byte: int
    end_byte: int


def _line_byte_offsets(source: str) -> list[int]:
    """Return 1-indexed byte offset of the start of each line in UTF-8 encoded source."""
    offsets = [0, 0]  # index 0 unused; line 1 starts at byte 0
    pos = 0
    for line in source.splitlines(keepends=True):
        pos += len(line.encode("utf-8"))
        offsets.append(pos)
    return offsets


def _pos_to_byte(source_lines: list[str], line_offsets: list[int], lineno: int, col: int) -> int:
    if lineno < 1:
        return 0
    if lineno > len(source_lines):
        return line_offsets[-1]
    line_str = source_lines[lineno - 1]
    return line_offsets[lineno] + len(line_str[:col].encode("utf-8"))


def _find_docstring_ranges(source: str) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Return ((start_line, start_col), (end_line, end_col)) for all module/class/function docstrings."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    ranges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.body:
                continue
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
                and first.end_lineno is not None
                and first.end_col_offset is not None
            ):
                ranges.append(
                    ((first.lineno, first.col_offset), (first.end_lineno, first.end_col_offset))
                )
    return ranges


def _in_ranges(
    start: tuple[int, int],
    end: tuple[int, int],
    ranges: list[tuple[tuple[int, int], tuple[int, int]]],
) -> bool:
    for r_start, r_end in ranges:
        if r_start <= start and end <= r_end:
            return True
    return False


def tokenize_with_spans(source: str, allow_partial: bool = False) -> list[TokenSpan]:
    """Tokenize Python source into normalized tokens with UTF-8 byte spans."""
    docstring_ranges = _find_docstring_ranges(source)
    source_lines = source.splitlines(keepends=True)
    line_offsets = _line_byte_offsets(source)

    fstring_start_type = getattr(tokenize, "FSTRING_START", None)
    fstring_middle_type = getattr(tokenize, "FSTRING_MIDDLE", None)
    fstring_end_type = getattr(tokenize, "FSTRING_END", None)

    result: list[TokenSpan] = []
    fstring_depth = 0
    fstring_begin_byte = 0
    skipped_docstring_on_line = False
    emitted_on_logical_line = False

    gen = tokenize.generate_tokens(io.StringIO(source).readline)
    try:
        for tok in gen:
            tok_type = tok.type
            tok_str = tok.string
            start = tok.start
            end = tok.end

            # Handle Python 3.12+ PEP 701 f-string tokens as a single <STR> token
            if fstring_start_type is not None and tok_type == fstring_start_type:
                if fstring_depth == 0:
                    fstring_begin_byte = _pos_to_byte(source_lines, line_offsets, *start)
                fstring_depth += 1
                continue
            if fstring_depth > 0:
                if fstring_end_type is not None and tok_type == fstring_end_type:
                    fstring_depth -= 1
                    if fstring_depth == 0:
                        end_byte = _pos_to_byte(source_lines, line_offsets, *end)
                        result.append(TokenSpan(STR_TOKEN, fstring_begin_byte, end_byte))
                        emitted_on_logical_line = True
                elif fstring_middle_type is not None and tok_type == fstring_middle_type:
                    continue
                continue

            if tok_type in (
                tokenize.ENCODING,
                tokenize.ENDMARKER,
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.INDENT,
                tokenize.DEDENT,
            ):
                continue

            if tok_type == tokenize.STRING:
                if _in_ranges(start, end, docstring_ranges):
                    skipped_docstring_on_line = True
                    continue
                s_byte = _pos_to_byte(source_lines, line_offsets, *start)
                e_byte = _pos_to_byte(source_lines, line_offsets, *end)
                result.append(TokenSpan(STR_TOKEN, s_byte, e_byte))
                emitted_on_logical_line = True
                continue

            if tok_type == tokenize.NUMBER:
                s_byte = _pos_to_byte(source_lines, line_offsets, *start)
                e_byte = _pos_to_byte(source_lines, line_offsets, *end)
                result.append(TokenSpan(NUM_TOKEN, s_byte, e_byte))
                emitted_on_logical_line = True
                continue

            if tok_type == tokenize.NEWLINE:
                if skipped_docstring_on_line and not emitted_on_logical_line:
                    skipped_docstring_on_line = False
                    continue
                s_byte = _pos_to_byte(source_lines, line_offsets, *start)
                e_byte = _pos_to_byte(source_lines, line_offsets, *end)
                result.append(TokenSpan(NEWLINE_TOKEN, s_byte, e_byte))
                skipped_docstring_on_line = False
                emitted_on_logical_line = False
                continue

            # Regular NAME, OP, etc.
            s_byte = _pos_to_byte(source_lines, line_offsets, *start)
            e_byte = _pos_to_byte(source_lines, line_offsets, *end)
            result.append(TokenSpan(tok_str, s_byte, e_byte))
            emitted_on_logical_line = True

    except (tokenize.TokenError, IndentationError):
        if not allow_partial:
            raise

    # Python's tokenize synthesizes a trailing NEWLINE at EOF even when the input
    # has no trailing newline. During live/partial completion, strip that phantom
    # NEWLINE so mid-line prefixes like "for i in " or "self." stay mid-line.
    if allow_partial and result and result[-1].token == NEWLINE_TOKEN:
        if not source.rstrip(" \t").endswith(("\n", "\r")):
            result.pop()

    return result


def tokenize_source(source: str, allow_partial: bool = False) -> list[str]:
    """Return only the normalized token strings."""
    return [t.token for t in tokenize_with_spans(source, allow_partial=allow_partial)]


def token_to_surface(token: str) -> str:
    """Convert a normalized token back to valid Python surface text for parsing/editing."""
    if token == STR_TOKEN:
        return '""'
    if token == NUM_TOKEN:
        return "0"
    if token == NEWLINE_TOKEN:
        return "\n"
    return token


def join_tokens_for_chars(tokens: Iterable[str]) -> str:
    """Serialize normalized tokens into a space-delimited character stream for letter n-grams."""
    return " ".join(tokens)
