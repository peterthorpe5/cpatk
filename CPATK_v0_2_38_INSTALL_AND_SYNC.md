# Install and sync CPATK v0.2.38 on the Mac

These commands update the existing checkout at
`/Users/PThorpe001/github_repos/cpatk` from the downloaded release bundle. The
rsync command deliberately does not use `--delete`, so unrelated local files
are not removed.

## 1. Check the existing repository first

```bash
cd /Users/PThorpe001/github_repos/cpatk
git status --short
git pull --ff-only origin main
```

If `git status --short` shows local work that is not already backed up or
committed, stop and resolve it before copying the release.

## 2. Unpack and rsync from Downloads

```bash
cd ~/Downloads
unzip -q CPATK_v0_2_38_release_bundle.zip

rsync -avh \
  --exclude='.git/' \
  --exclude='.DS_Store' \
  --exclude='._*' \
  CPATK_v0_2_38_release_bundle/cpatk_v0_2_38_source/ \
  /Users/PThorpe001/github_repos/cpatk/
```

The v0.2.38 source intentionally removes two previously tracked macOS sidecar
files. Because the safe rsync command does not delete files, record those exact
deletions with Git:

```bash
cd /Users/PThorpe001/github_repos/cpatk
git rm --ignore-unmatch .DS_Store real_tests/.DS_Store
```

## 3. Verify before committing

```bash
cd /Users/PThorpe001/github_repos/cpatk
git status --short
git diff --check

python -m pip install -e ".[test]"
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m pytest -q
```

For native contrastive tests, install the appropriate PyTorch build for the Mac
and rerun the suite. The release bundle's `SHA256SUMS.txt` can be checked from
Downloads with:

```bash
cd ~/Downloads/CPATK_v0_2_38_release_bundle
shasum -a 256 -c SHA256SUMS.txt
```

## 4. Commit and push

```bash
cd /Users/PThorpe001/github_repos/cpatk
git add -A
git status --short
git commit -m "Release CPATK v0.2.38"
git push origin main
```

Optional annotated release tag:

```bash
cd /Users/PThorpe001/github_repos/cpatk
git tag -a v0.2.38 -m "CPATK v0.2.38"
git push origin v0.2.38
```

## 5. Install the built wheel instead of editable source (optional)

```bash
cd ~/Downloads/CPATK_v0_2_38_release_bundle
python -m pip install --upgrade dist/cpatk-0.2.38-py3-none-any.whl
cpatk-runtime-info --output cpatk_v0_2_38_runtime_info.tsv
```
