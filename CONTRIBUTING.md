# Contributing to MotionGraph

Thank you for contributing to MotionGraph!

## Development Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## Quality Checks

Run linting and tests before opening a pull request:

```bash
ruff check src tests
pytest
```

## Guidelines

- Keep PRs focused and modular.
- Add unit tests for new video sampling, temporal localization, dataset splitting, or model changes.
- Preserve source-video-disjoint dataset splitting to avoid clip-level data leakage.
- Never introduce `pickle`-based checkpoint loading or `shell=True` subprocess calls.
