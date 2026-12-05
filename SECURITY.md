# Security

- **Secrets never enter the repository.** `.gitignore` covers config, state, runs and credential
  file names. `hooks/pre-commit` (enabled by `install.sh` via `core.hooksPath`) runs
  `scripts/privacy_check.py --staged` and `gitleaks git --staged`. CI repeats both over the full
  history. The privacy check also searches for every term in the git-ignored
  `local/private-terms.txt` (for example account usernames).
- **The token** lives only in the macOS login Keychain. It is never written to agent configs, logs,
  job bundles or this repository. It is imported only from a human terminal, and verified by
  introspection before use.
- **Uploads** to Kaggle are scanned for credential-looking content and file names. Kernels and
  datasets are private.
- **Agents** cannot submit to competitions, make notebooks public, print or change credentials, or
  delete Kaggle resources through kgx.

If you find a credential in this repository or its history: revoke it at kaggle.com/settings
(API → expire token) first, then rewrite history.
