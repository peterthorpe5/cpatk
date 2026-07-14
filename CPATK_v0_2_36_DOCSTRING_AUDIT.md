# CPATK v0.2.36 docstring audit

## Scope

The complete Python package was audited rather than limiting documentation to
new v0.2.36 functions. The audited source contains 490 functions and methods.

## Required standard

Every function and method now contains a NumPy-style docstring with:

- a purpose summary describing the operation;
- a typed `Parameters` entry for every non-`self`/`cls` argument;
- a typed `Returns` or `Yields` section;
- a contextual description of returned tables, arrays, masks, models, paths,
  scalar values or mappings;
- a `Raises` section for explicitly raised exceptions;
- descriptions of important side effects such as files written or models
  serialised where relevant.

The audit removed older boilerplate descriptions such as “calculated result
produced by”, “flag controlling whether”, and “resolved or formatted text
value”. These phrases are now prohibited by the v0.2.36 documentation test.

## Automated enforcement

`tests/test_cpatk_v0_2_36.py` parses every Python module with the standard
library `ast` module and verifies:

1. every function has a docstring;
2. every argument is documented in `Parameters`;
3. every function has `Returns` or `Yields`;
4. known vague placeholder phrases are absent;
5. core contrastive APIs have substantive scientific documentation.

The package also passes:

```text
pydocstyle cpatk --convention=numpy
ruff check cpatk tests/test_cpatk_v0_2_36.py
ruff format --check cpatk tests/test_cpatk_v0_2_36.py
```

## Verification outcome

```text
Functions and methods audited: 490
Documentation-test failures:   0
Pydocstyle failures:            0
Ruff lint failures:             0
Ruff formatting failures:       0
```

This audit is intended to remain a permanent release gate so future package
updates cannot introduce undocumented or vaguely documented functions.
