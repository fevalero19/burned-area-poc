# Contributing

## Setup

```bash
pip install -e ".[dev]"
pre-commit install   # runs ruff and mypy before every commit
pytest
```

## Workflow

1. Branch from `main` (`feat/...`, `fix/...`, `exp/...` for experiments).
2. Keep PRs small: under ~300 changed lines, one idea per PR.
3. Open the PR with the template filled in. CI must be green before review.
4. At least one approving review before merging. Squash-merge.

Notebooks are for exploring. Anything that another step depends on moves into `src/burnscan/`
with type hints and a test.

## Code review

### Giving a review

- **Start with the result, then the code.** Does the change do what the PR says? If metrics
  moved, are they reported per region, and is the test set the same as before?
- **Check for leakage.** Any change to data loading or splitting: can a test scene, or a
  neighbouring tile of it, end up in training?
- **Explain the why.** "This loops over pixels in Python; vectorising it keeps `predict` fast on
  a full tile" is more useful than "vectorise this".
- **Ask before asserting.** "What happens when the post image is fully clouded?" lets the author
  explain or find the bug.
- **Label the weight of each comment:** `blocking:` must change before merge, `suggestion:` worth
  considering, `nit:` style or taste, fine to ignore.
- **Say what is good too.** It tells the author what to keep doing.
- Review within one working day. If a PR is too large to review well, ask for it to be split.

### Receiving a review

- Reply to every comment: fix it, or explain why not. Resolve threads only once both agree.
- Comments are about the code, not about you. If a comment is unclear, ask.
- When the same comment comes up twice, add it to this checklist or automate it (lint rule, test).
- Push fixes as new commits during review so the reviewer can see what changed.

### Checklist

- [ ] Tests cover the new behaviour, including an edge case (clouds, empty masks, NaN).
- [ ] Public functions have type hints and a docstring stating units and array shapes.
- [ ] No hard-coded paths or credentials.
- [ ] Benchmark numbers are reproducible with the seed in the PR.
