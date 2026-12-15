#!/usr/bin/env python3
"""Inline local headers for CodinGame; strip #ifndef GA_CODINGAME blocks and enforce < 100 KB limit."""
import argparse
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"\s*(?://.*)?$')
PRAGMA_ONCE_RE = re.compile(r'^\s*#pragma\s+once\s*(?://.*)?$')
IFNDEF_CG_RE = re.compile(r'^\s*#ifndef\s+GA_CODINGAME\s*(?://.*)?$')
IFDEF_CG_RE = re.compile(r'^\s*#ifdef\s+GA_CODINGAME\s*(?://.*)?$')
ANY_IF_RE = re.compile(r'^\s*#if(?:def|ndef)?\b')
ELSE_RE = re.compile(r'^\s*#else\s*(?://.*)?$')
ENDIF_RE = re.compile(r'^\s*#endif\b')
COMMENT_RE = re.compile(r'^\s*//.*$')
CODIN_LIMIT = 100000

def strip_codingame_ifdefs(lines):
    """Evaluate top-level/nested #ifndef GA_CODINGAME / #ifdef GA_CODINGAME blocks statically."""
    out = []
    # Stack entries: ('cg', active_bool) or ('other', active_bool)
    stack = []
    def active():
        return all(a for _, a in stack)
    for line in lines:
        if IFNDEF_CG_RE.match(line):
            stack.append(('cg', False))
            continue
        if IFDEF_CG_RE.match(line):
            stack.append(('cg', True))
            continue
        if ANY_IF_RE.match(line):
            parent_ok = active()
            stack.append(('other', parent_ok))
            if parent_ok:
                out.append(line)
            continue
        if ELSE_RE.match(line):
            kind, cur = stack[-1]
            if kind == 'cg':
                stack[-1] = ('cg', not cur)
            else:
                if active():
                    out.append(line)
            continue
        if ENDIF_RE.match(line):
            kind, _ = stack.pop()
            if kind == 'other' and active():
                out.append(line)
            continue
        if active():
            out.append(line)
    assert not stack, 'Unbalanced #if/#endif while exporting'
    return out

def strip_inline_comment(line):
    """Strip trailing // comment safely outside string/char literals (not inside raw strings)."""
    in_str = False
    in_chr = False
    esc = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if esc:
            esc = False
            i += 1
            continue
        if in_str:
            if ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
        elif in_chr:
            if ch == '\\':
                esc = True
            elif ch == "'":
                in_chr = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == '/' and i + 1 < n and line[i + 1] == '/':
                return line[:i].rstrip()
        i += 1
    return line.rstrip()

def minify_lines(lines):
    """Safe line minification: drops // comments and leading indentation outside raw strings / block comments."""
    out = []
    in_block_comment = False
    in_raw_string = False
    prev_backslash = False
    for line in lines:
        if in_raw_string:
            out.append(line)
            if ')"' in line:
                in_raw_string = False
            continue
        if in_block_comment:
            if '*/' in line:
                in_block_comment = False
            continue
        if prev_backslash:
            out.append(line)
            prev_backslash = line.endswith('\\')
            continue
        stripped = line.lstrip()
        if not stripped:
            continue
        if COMMENT_RE.match(stripped) and not stripped.endswith('\\'):
            continue
        if '/*' in stripped and '*/' not in stripped:
            in_block_comment = True
            before = stripped.split('/*', 1)[0].rstrip()
            if before:
                out.append(before)
            continue
        if 'R"(' in stripped and ')"' not in stripped:
            in_raw_string = True
            prev_backslash = stripped.endswith('\\')
            out.append(stripped)
            continue
        if not stripped.endswith('\\'):
            stripped = strip_inline_comment(stripped)
            if not stripped:
                continue
        prev_backslash = stripped.endswith('\\')
        out.append(stripped)
    return out

def build_export(minify=False):
    seen = set()

    def expand(path):
        resolved = path.resolve()
        if resolved in seen:
            return []
        seen.add(resolved)
        raw_lines = strip_codingame_ifdefs(resolved.read_text().splitlines())
        output = []
        for line in raw_lines:
            if PRAGMA_ONCE_RE.match(line):
                continue
            m = INCLUDE_RE.match(line)
            if m:
                include = m.group(1)
                if include.endswith('historical_tsp.hpp') or include.endswith('alloc_tracker.hpp'):
                    continue
                rel = resolved.parent / include
                target = rel if rel.exists() else (root / 'include' / include)
                output.extend(expand(target))
            else:
                output.append(line)
        return output

    lines = expand(root / 'apps' / 'tsp.cpp')
    if minify:
        lines = minify_lines(lines)
    header = '// Generated by tools/export_codingame.py; edit library sources.\n#define GA_CODINGAME\n'
    return header + '\n'.join(lines) + '\n'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--minify', action='store_true', help='Strip full-line comments and leading indentation')
    p.add_argument('--output', type=Path, default=root / 'codingame' / 'travelling_salesman.cpp')
    args = p.parse_args()
    code = build_export(minify=args.minify)
    if len(code.encode('utf-8')) >= CODIN_LIMIT and not args.minify:
        code = build_export(minify=True)
    size = len(code.encode('utf-8'))
    if size >= CODIN_LIMIT:
        print(f'ERROR: exported file is {size} bytes (>= {CODIN_LIMIT} CodinGame limit)', file=sys.stderr)
        sys.exit(1)
    args.output.write_text(code)

if __name__ == '__main__':
    main()
