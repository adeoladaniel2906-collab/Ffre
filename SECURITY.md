# Security policy

ORACLE is a research prototype, not a hardened production system. Do not use it as the sole basis for safety-critical decisions.

## Reporting a vulnerability

Please do not publish exploitable details in a public issue. Use GitHub's private vulnerability reporting or security advisory workflow for this repository when available. If private reporting is unavailable, contact the repository maintainers through a private GitHub channel before disclosing details publicly.

## Data and model handling

- Do not commit credentials, API keys, private videos, personal data, or confidential datasets.
- Treat model files and media as untrusted inputs.
- Keep optional native dependencies isolated from the dependency-free core.
- Do not add arbitrary code execution, automatic remote model downloads, or silent media uploads.
- Validate file paths, decoded frame dimensions, numeric values, timestamps, and coordinate frames at system boundaries.

Security reports should include the affected commit, a concise impact description, and a minimal reproduction that does not expose private data.
