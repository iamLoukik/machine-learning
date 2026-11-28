# Contributing

Thanks for considering a contribution.

This repository is a learning-oriented collection of machine-learning implementations. Changes should make the underlying mathematics easier to inspect and should remain small, reproducible, and well tested.

## Before starting

- For a new algorithm or a substantial change, open an issue first so the scope can be discussed.
- Check existing issues and pull requests to avoid duplicating work.
- Keep each pull request focused on one algorithm or one clearly related improvement.

## Development setup

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -e ".[dev]"
```

## Tests

Run the full test suite before opening a pull request:

```bash
python -m pytest -q
```

Add tests for:

- A small, deterministic example with a known result.
- Relevant edge cases and invalid inputs.
- Shape and type validation where applicable.

## Algorithm contributions

A new implementation should include:

1. The mathematical objective, assumptions, or decision rule.
2. A readable implementation with clear input validation.
3. A reproducible example in the README or an examples directory.
4. Tests that verify both expected behavior and important failure cases.
5. A short note about computational complexity and known limitations.

Prefer NumPy for foundational numerical work. Avoid introducing large frameworks unless the algorithm genuinely requires them.

## Pull requests

- Explain the problem and the approach.
- Link the related issue when one exists.
- List the commands used to test the change and their results.
- Keep unrelated formatting or refactoring out of the pull request.
