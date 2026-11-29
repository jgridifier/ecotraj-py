# Releasing ecotrajpy

## One-time setup (Jared does this once)

### Accounts and 2FA

- Ensure your PyPI account at pypi.org has 2FA enabled.
- Same for test.pypi.org.

### Pending publishers (trusted publishing, no token stored)

Configure a **pending publisher** on each index so GitHub Actions can publish
via OIDC without a stored API token.

**PyPI** (pypi.org → Your account → Publishing):
- Project name: `ecotrajpy`
- Owner: `jgridifier`
- Repository: `ecotraj-py`
- Workflow: `release.yml`
- Environment: `pypi`

**TestPyPI** (test.pypi.org → Your account → Publishing):
- Same fields, but environment: `testpypi`

### GitHub environments

In the repo settings (Settings → Environments), create two environments:

- `testpypi` — no special rules required
- `pypi` — optionally add `jgridifier` as a required reviewer for extra safety

## Shipping a release

### Dry run to TestPyPI (always do this first)

1. Go to Actions → **release** → Run workflow (branch: `main`).
2. Watch the `build` job pass, then `testpypi` publish to test.pypi.org.
3. Install from TestPyPI and smoke-test if you like:
   ```
   pip install -i https://test.pypi.org/simple/ ecotrajpy==0.1.0
   python -c "import ecotrajpy; print(ecotrajpy.__version__)"
   ```

### Publish to PyPI (tag push triggers everything)

1. Update `CHANGELOG.md`: move items from `[Unreleased]` into a new
   `[0.1.0] - YYYY-MM-DD` section.
2. Confirm `version` in `pyproject.toml` matches the tag you are about to push.
3. Commit and merge to `main`.
4. Tag and push:
   ```
   git tag v0.1.0
   git push origin v0.1.0
   ```
5. The `release` workflow fires:
   - **build** — builds the wheel + sdist, checks metadata, verifies the tag
     matches the pyproject version, tests the wheel, uploads `dist/` as an
     artifact.
   - **testpypi** — publishes to test.pypi.org (dry run, `skip-existing: true`).
   - **pypi** — publishes to pypi.org (runs only on a `v*` tag push).

Nothing publishes until the pending publishers are configured and the tag is
pushed.
