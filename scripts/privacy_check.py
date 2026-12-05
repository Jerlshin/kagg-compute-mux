#!/usr/bin/env python3
"""Fail if files about to be published contain credentials or personal identifiers.

    python3 scripts/privacy_check.py            # tracked files (CI)
    python3 scripts/privacy_check.py --staged   # the staged versions (pre-commit hook)
    python3 scripts/privacy_check.py --history  # every blob in history + author/committer e-mails

Built-in patterns: Kaggle API tokens (KGAT_...), other common API keys and private keys, e-mail
addresses outside placeholder domains, and absolute home-directory paths. In addition, every line of
local/private-terms.txt (git-ignored; e.g. Kaggle usernames, real names) is searched for,
case-insensitively. Matches are printed masked.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ALLOWED_EMAIL_DOMAINS = ("example.com", "example.org", "users.noreply.github.com", "anthropic.com")
PATTERNS = {
    "Kaggle API token": re.compile(r"KGAT_[A-Za-z0-9]{16,}"),
    "Kaggle legacy key": re.compile(r'"key"\s*:\s*"[0-9a-f]{32}"'),
    "e-mail address": re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+\.)+[A-Za-z]{2,}"),
    "home directory path": re.compile(r"/(?:Users|home)/(?!you\b|USER\b|runner\b|\$|<)[A-Za-z0-9._-]+/"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"),
    "Anthropic/OpenAI key": re.compile(r"\bsk-(ant-)?[A-Za-z0-9_-]{32,}"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "Google OAuth token": re.compile(r"\bya29\.[A-Za-z0-9_-]{20,}|\b1//0[A-Za-z0-9_-]{20,}"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
SELF = "scripts/privacy_check.py"
ROOT = Path(__file__).resolve().parents[1]


def private_terms() -> list[str]:
    f = ROOT / "local" / "private-terms.txt"
    if not f.exists():
        return []
    return [t.strip() for t in f.read_text().splitlines() if t.strip() and not t.startswith("#")]


def mask(s: str) -> str:
    return s[:3] + "***" if len(s) > 6 else "***"


def allowed_email(addr: str) -> bool:
    domain = addr.lower().rsplit("@", 1)[-1]
    return any(domain == d or domain.endswith("." + d) for d in ALLOWED_EMAIL_DOMAINS)


def scan_text(where: str, text: str, terms: list[str]) -> int:
    n = 0
    term_res = [re.compile(re.escape(t), re.I) for t in terms]
    for lineno, line in enumerate(text.splitlines(), 1):
        for label, rx in PATTERNS.items():
            for m in rx.finditer(line):
                if label == "e-mail address" and allowed_email(m.group(0)):
                    continue
                n += 1
                print(f"{where}:{lineno}: {label}: {mask(m.group(0))}")
        for rx in term_res:
            if rx.search(line):
                n += 1
                print(f"{where}:{lineno}: private term: {mask(rx.pattern)}")
    return n


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True).stdout


def main() -> int:
    terms = private_terms()
    findings = 0
    staged = "--staged" in sys.argv
    if staged:
        names = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode().split("\0")
    else:
        names = git("ls-files", "-z").decode().split("\0")
    for path in filter(None, names):
        if path == SELF:
            continue
        raw = git("show", f":{path}") if staged else (ROOT / path).read_bytes()
        try:
            findings += scan_text(path, raw.decode("utf-8"), terms)
        except UnicodeDecodeError:
            print(f"{path}: binary file; review it by hand")
            findings += 1
    if "--history" in sys.argv:
        for line in git("log", "--all", "--format=%H %ae %ce").decode().splitlines():
            commit, *emails = line.split()
            for e in emails:
                if not allowed_email(e):
                    findings += 1
                    print(f"commit {commit[:8]}: author/committer e-mail {mask(e)}")
        for line in git("rev-list", "--all", "--objects").decode().splitlines():
            oid, _, path = line.partition(" ")
            if not path or path == SELF or git("cat-file", "-t", oid).strip() != b"blob":
                continue
            try:
                findings += scan_text(f"history:{path}@{oid[:8]}", git("cat-file", "blob", oid).decode(), terms)
            except UnicodeDecodeError:
                continue
    print(f"privacy check: {findings} finding(s)" + ("" if terms else " (no local/private-terms.txt)"))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
