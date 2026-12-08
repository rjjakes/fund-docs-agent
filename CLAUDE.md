# fund-docs-agent

## Code style

Code should pass:
https://peps.python.org/pep-0008/
except its "Maximum Line Length" section: lines have no length limit.
Ruff checks this. Run `uv run ruff check .` from this folder.

- **Readable code.** Names say what a thing is, such as `fund_id`, not `fid`. Each function does one job. No dense one-liners.
- **Type hints** go on function signatures, not on local variables.
- **Comments read as if a person wrote them.** Docstrings follow the same rules.
  - A comment says why, not what. A comment that repeats the code is deleted.
  - Full sentences, written literally, in British spelling, such as "normalise" and "behaviour".
  - No step banners such as `# Step 1:`, and no emoji.
  - None of these words: "robust", "seamless", "leverage", "comprehensive", "ensure", "utilise".
  - A docstring says in a sentence or two what the file or function is for. It has no Args or Returns list that repeats the signature.

## Making changes

- **Small steps.** Each change does one thing. After each change, run `uv run ruff check .` and `uv run pytest` from this folder. A change works only once both pass.
- **The tests use a fake model**, a stand-in that plays back fixed replies, so they need no API key and cost nothing.

## Commits

- The commit message follows Conventional Commits 1.0.0 (https://www.conventionalcommits.org/en/v1.0.0/): `<type>[optional scope]: <description>`, such as `feat: build the search index from the Artemis PDFs`. Besides `feat` and `fix`, the specification allows other types, such as `refactor`, `test`, `docs`, `build` and `chore`.
- The message has no body. After a blank line, it has one footer, which says that AI was used: `Assisted-by: MODEL_NAME`, where MODEL_NAME is the model's name with hyphens for spaces, such as Claude-Opus-5.5. There is no other footer, such as Co-Authored-By.

```
feat: build the search index from the Artemis PDFs

Assisted-by: Claude-Opus-5.5
```
