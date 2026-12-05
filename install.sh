#!/bin/sh
# Install or update kgx from this checkout. Safe to re-run; it never reads or writes credentials.
#
#   ./install.sh                 venv + locked deps + config + git hooks + ~/.local/bin/kgx + agent registration
#   KGX_NO_LINK=1 ./install.sh   skip ~/.local/bin and agent registration (e.g. a test checkout)
#
# Requirements: macOS (login Keychain), uv (https://docs.astral.sh/uv/).
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
cd -- "$root"

command -v uv >/dev/null 2>&1 || { echo "install: uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }
[ "$(uname -s)" = Darwin ] || echo "install: warning: kgx keeps its token in the macOS login Keychain" >&2

# 1. private virtual environment with the locked dependencies
[ -x venv/bin/python ] || uv venv --quiet --python 3.12 venv
uv pip sync --quiet --python venv/bin/python requirements.lock
site=$(venv/bin/python -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s\n' "$root/src" > "$site/kagg_compute_mux.pth"

# 2. local configuration and private state (never tracked by git)
if [ ! -f config.toml ]; then
  cp config.example.toml config.toml
  echo "install: created config.toml: set [account] label and username before first use"
fi
chmod 600 config.toml
mkdir -p state runs local && chmod 700 state runs local

# 3. commit guard: privacy check + gitleaks on every commit
if git -C "$root" rev-parse --git-dir >/dev/null 2>&1; then
  git -C "$root" config core.hooksPath hooks
fi

# 4. command on PATH, then agent registration (Claude Code, Codex, Antigravity) and skill links
if [ -z "${KGX_NO_LINK:-}" ]; then
  mkdir -p "$HOME/.local/bin"
  link="$HOME/.local/bin/kgx"
  if [ ! -e "$link" ] && [ ! -L "$link" ]; then
    ln -s "$root/bin/kgx" "$link"
  elif [ -L "$link" ] && [ "$(readlink "$link")" = "$root/bin/kgx" ]; then
    :
  else
    echo "install: $link exists and is not this kgx; left untouched (use $root/bin/kgx)" >&2
  fi
  case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "install: add ~/.local/bin to PATH" >&2 ;; esac
  bin/kgx agents install
fi

bin/kgx --version
cat <<'NEXT'
install: done. Next:
  1. edit config.toml: [account] label and username (and [agents] claude_config_dirs)
  2. kgx auth import /path/to/token-file      # in your own terminal; or: kgx auth import - < file
  3. kgx doctor
NEXT
