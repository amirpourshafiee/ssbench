# Releasing dashcv

## Once, before the first release

1. Make an account on https://pypi.org with two-factor authentication.
2. Open https://pypi.org/manage/account/publishing/ and add a pending publisher for GitHub:

   | field | value |
   |---|---|
   | PyPI Project Name | `dashcv` |
   | Owner | `amirpourshafiee` |
   | Repository name | `dashcv` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

   This does not reserve the name. The first release does.

## Every release

1. Set `__version__` in `src/dashcv/__init__.py`, add a section to `CHANGELOG.md`, and merge.
2. Optional rehearsal: Actions, publish, Run workflow. It builds and checks everything and uploads nothing.
3. On GitHub: Releases, Draft a new release. Tag `v` plus the version (`v0.1.0`) on `main`, then Publish release. The upload follows by itself after 5 to 10 minutes.

**A version can never be replaced on PyPI**, only withdrawn ("yanked"). A mistake means a new version number. The workflow therefore stops if the tag, the version and the changelog disagree, or if
a package is missing.
