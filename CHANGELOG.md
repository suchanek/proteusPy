<img src="logo.png" alt="ProteusPy Logo" style="width:25%;">

# ChangeLog

Notable changes to the ``proteusPy`` project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- **pyarrow 27.0.0** in the lock, for CVE-2026-111497 (critical), a flaw in
  the Brotli decoder it carries, fixed in 26.0.1. The backbone loader reads
  and writes Parquet files with it.
- **docutils 0.23.2** in the lock, for CVE-2026-144963 (high) and
  CVE-2026-144966, both fixed in 0.23.1. Only the development tools use it.
- **kaleido 1.5.2** in the lock, up from 1.3.0. It does not use orjson, which
  has CVE-2026-120506 (critical) and two more CVEs with no fixed version. Only
  the optional `viz` group uses it.

## [0.103.0] - 2026-12-10

### Changed

- **turtlend 0.1.2 is the floor**, up from 0.1.1, and the lock moves to it.

### Removed

- **Dead files in the repository.** `old/`, `analysis/`, `runs/`, stray root
  files, duplicate logos and notebooks, workflow files that never ran, and the
  copies in `data/` of files in `proteusPy/data/`. The Pepys, Nomic, MLP and
  CIFAR-10 benchmarks, which are not disulfide work, move to the WaveRider
  repository. The installed package is unchanged.

### Fixed

- **Links from the chapter, the JOSS paper and the README.**
  `programs/DisulfideExtractor.py` runs the packaged extractor, and
  `DisulfideClassesPlayground.ipynb` is back in `notebooks/`. The README's two
  Qt viewer links point at `proteusPy/qt5viewer.py`.
- **`DisulfideTree.snippet` on a single disulfide.** It raised
  `AttributeError`, because `snippet_for_disulfide` read `torsion_energy` and
  a `Disulfide` has `energy`.
- **Bonds that differ only by chain are separate nodes.** `DisulfideTree` and
  `graph_from_disulfides` named a bond by its PDB id and residue numbers, so
  255 of the subset's 5,000 bonds and 8,701 of the full database's 175,277
  had no node of their own. The key now carries the chains, as
  in `2q7q_75D_140D`, and matches the database id; look up members by it.

## [0.102.0] - 2026-12-10

### Changed

- **`DisulfideTree` is binary > quadrant > octant.** The sextant tier is
  gone from the tree: `LEVELS` is `("binary", "quadrant", "octant")`, the
  tree has no `...s` nodes, `DisulfideTree.levels` and its `repr` have no
  sextant count, and `parent_class_id` takes `("quadrant", "binary")` or
  `("octant", "quadrant")`. Octant classes sit one level higher, so
  `max_depth=3` reaches them in `text_tree`, `png_tree` and `tree_3d`. The
  sextant classification itself is unchanged: `classify_angles(angles, 6)`,
  `LEVEL_BASES`, `LEVEL_SUFFIXES`, the `sextant` entry of a disulfide's
  snippet, `DisulfideClassManager` and the loader's sextant classes all
  work as before.

### Fixed

- **`DisulfideTree` hung classes from parents that did not contain them.**
  The parent of a class was found from the center angle of each segment,
  which only works when the child base is a multiple of the parent base.
  60 degree sextant segments straddle the 90 degree quadrant edges and 45
  degree octant segments straddle the sextant edges, so on the 5,000-bond
  subset 3,308 bonds sat under a quadrant class that was not their own and
  2,955 under a sextant class that was not their own, and occupancy did not
  sum down a branch. No parent map fixes this: assigning each class to the
  parent holding most of its members still misplaces 28% and 37% of the
  bonds. With the tiers at bases 2, 4 and 8 every bond sits under its own
  class at each tier and a class's occupancy is the sum of its children's.
  A parent map between bases that do not nest now raises `ValueError`.
- **The chapter's title.** `CITATION.cff` and the README cite the Springer
  chapter by its final title, "Structural Analysis of Disulfide Bonds in
  the Worldwide Protein Data Bank Using proteusPy"; the proof corrections
  changed "RCSB" to "Worldwide". The DOI is unchanged.

### Security

- **Lock patched for 39 Dependabot alerts.** Relocked filelock 4.4.2 (30
  alerts), soupsieve 4.1.4 (4, 2 high), tornado 6.6.2 (4) and pylint 4.2.0
  (1), with astroid 4.4.1. No floor in `pyproject.toml` changes; none of
  the four is imported by proteusPy itself. The suite passes on the new
  lock.

## [0.101.1] - 2026-10-26

### Security

- **Dependencies patched for 59 Dependabot alerts and one more from a
  `pip-audit` of the full install.** Floors raised to `pillow>=13.0.0` (41
  alerts, 5 critical) and `setuptools>=84.1.0`; relocked certifi
  2026.10.23, filelock 4.2.4, virtualenv 21.14.13, nbconvert 7.17.2 and
  jupyter-server 2.21.1 (PYSEC-2026-4054, which Dependabot had not
  flagged). A `pip-audit` of every installed group and extra (246
  packages), and of the locked versions of the 25 Linux, CUDA and Windows
  packages a macOS install leaves out, finds no known vulnerabilities.
  The suite passes on Pillow 13; proteusPy's `Image.open`, `Resampling`
  and `ImageFont` calls are unchanged.

## [0.101.0] - 2026-10-26

### Added

- **Web export for The Knowledge Press: The Disulfides**
  (`proteusPy/export_web.py`, console script `proteusPy.export_web`).
  `proteusPy.export_web --database subset|full --out DIR` writes
  `catalog.json` (18 groves by class family, the 32 binary classes as
  lines, their quadrant and octant classes), one class card per class under
  `classes/`, one bond card per sampled member under `bonds/`, and
  `atoms.json`, the atom order, colors, radii and bond tables of
  `DisulfideVisualization._render_ss`. The tiers are binary > quadrant >
  octant, computed with `classify_angles` at bases 2, 4 and 8, which nest
  exactly; `DisulfideTree`'s sextant tier does not, and is not used. Octant
  classes under `--min-members` (default 2 on the subset, 20 on the full
  database) fold into a `<quadrant id>-other` tip; each octant class carries
  up to `--members-per-class` (default 12) members, lowest energy first.
  Models come from `SS_consensus_class_32.pkl` and
  `SS_consensus_class_oct.pkl`, else from the class's consensus torsions.
  The home disulfide defaults to the lowest-energy bond, 2q7q_75D_140D on
  the full database. Only bonds within `CA_CUTOFF` and `SG_CUTOFF` are
  exported (`--ca-cutoff`, `--sg-cutoff`; -1 keeps every bond), by
  `filter_by_distance`'s rule, 0 < distance < cutoff: the published set,
  158,965 of the full loader's 175,277 bonds in 35,367 structures, and
  4,575 of the subset's 5,000. The catalog records the filter and the
  unfiltered count. The constants are the 95th percentiles of the full
  database's Ca and Sg distances (6.7052 and 2.1218 A), rounded;
  `DisulfideLoader(percentile=95)` applies them unrounded and keeps
  158,938 bonds in 35,375 structures, the analysis notebooks' counts. The
  export uses the constants, so it matches the published set. The
  chapter's text gives the Sg cutoff as 2.52 A; that would keep 164,030
  bonds, so the published counts come from 2.12 A. The full export loads in 5 s and writes about 52 MB in
  4 s more.

### Fixed

- **`programs/class_analysis_mp.py` and `programs/test_hexbin.py` ran
  again.** Both still passed `cutoff=` and `sg_cutoff=` to `Load_PDB_SS`,
  which has taken only `percentile` since v0.99.34. The class analysis now
  builds its loader as `DisulfideLoader(cutoff=CA_CUTOFF,
  sg_cutoff=SG_CUTOFF)`, the published set (158,965 bonds, 35,367
  structures, 8,534 octant classes, in about 24 s from the master list);
  its workers only look bonds up by id, so they use the prebuilt loader.
  `test_hexbin` drops its `-1.0` cutoffs, which were the default.

## [0.100.7] - 2026-10-22

### Changed

- **Viewer Docker image rebuilt on `python:3.12-slim`** (`viewer/dockerfile`).
  The Miniconda base and conda environment are gone: pip installs CPU-only
  torch (needed through `pydssp`; the PyPI build for amd64 adds several GB of
  CUDA libraries), then `proteusPy==<version>` and `panel`. The database is
  copied with `--chown` so it is stored once. Local image: 4.21 GB, down from
  an 8.66 GB compressed push. `make docker`, `docker_hub` and `docker_github`
  pass the version as a build argument, keep the build cache (no
  `--no-cache`), and name the Build Cloud builder with `--builder` instead of
  switching the global default.
- **The viewer reports proteusPy's version** instead of a hard-coded `0.99.1`
  (`viewer/rcsb_viewer.py`, `proteusPy/rcsb_viewer.py`).
- Development lock: pyvista 0.48.4 -> 0.49.1. The suite and every
  `_render_ss` style run clean on 0.49.1 with its deprecation warnings as
  errors.

### Fixed

- `DisulfideVisualization` passes `center` and `direction` to `pv.Cylinder` by
  keyword. PyVista 0.49 warns on positional arguments and 0.50 will raise
  `TypeError`.

### Documentation

- README: the Docker section builds with `make docker`, fixes the `docker
  run` flag (`--name`, not `--n`), and states the memory need: the loaded
  database peaks at about 7 GB, so Docker needs at least 8 GB.
- **JOSS paper source restored and corrected** (`paper/`). The source of the
  2024 JOSS paper (10.21105/joss.06169) was no longer in the repository; it
  is restored from the v0.96.31 Zenodo archive (10.5281/zenodo.13241499) that
  the paper was accepted on. Two errors fixed: the torsional-energy equation
  now applies the 2.0 coefficient to both `chi1` and `chi5`, as the code
  always has, and the Schmidt 2006 reference now carries its real title,
  authors and pages (Schmidt, Ho and Hogg, "Allosteric Disulfide Bonds",
  Biochemistry 45:7429-7433).

## [0.100.6] - 2026-10-06

### Security

- **Dependency floors raised for four Dependabot alerts** (#58). The fix is
  declared in `pyproject.toml`, not just re-locked, so it survives the next
  `poetry lock`:
  - `urllib3>=2.8.0`, now a declared main dependency (it was transitive via
    `requests`): CVE-2026-97687, CVE-2026-97689, CVE-2026-97688.
  - `virtualenv>=21.7.11` in the dev group (transitive via `pre-commit`):
    CVE-2026-102930, CVE-2026-102937, CVE-2026-102925, CVE-2026-102938.
    The lock resolves to 21.14.5, which moves `python-discovery` to 1.6.1.
  - `jupyterlab>=4.6.4` in the jupyter group (transitive via `jupyter`):
    CVE-2026-102831, CVE-2026-102904, CVE-2026-102830.
  - `notebook` floor raised from `>=7.5.6` to `>=7.6.3`: CVE-2026-102831.

  Nothing in proteusPy's own code changes. 289 tests pass.

## [0.100.5] - 2026-10-05

### Changed

- **`turtlend` floor raised from `>=0.1.0` to `>=0.1.1`**, the current
  release; the lock moves to 0.1.1. proteusPy 0.100.4 shipped still pinning
  0.1.0. 289 tests pass.

## [0.100.4] - 2026-10-05

### Fixed

- **Torsional energy equation in the docs.** The `Disulfide` docstring and
  the `DisulfideAnalysis` notebook gave the `chi5` term a coefficient of 1.0;
  the code has always used 2.0 for both `chi1` and `chi5`. With the written
  coefficients the minimum possible energy is 1.49 kcal/mol, not the 0.49
  kcal/mol the code reports for 2q7q 75D-140D. The code and every computed
  energy are unchanged; the pdoc site is regenerated to match (#56).

- **`pyarrow` is now a declared main dependency.** It was used but never
  declared: `BackboneLoader` imports it for parquet I/O, and unpickling the
  full `PDB_SS_ALL_LOADER.pkl` needs it because the loader holds
  arrow-backed pandas data. A clean install could not run
  `Load_PDB_SS(subset=False)` and failed with
  `ModuleNotFoundError: No module named 'pyarrow'`. Locked at 25.0.1; 289
  tests pass.

### Changed

- **`Turtle3D`, `TurtleND` and `Vector3D` now come from the `turtlend`
  package** ([PyPI](https://pypi.org/project/turtlend/), BSD-3-Clause, NumPy
  only). This repo and WaveRider each carried an identical copy of
  `turtle3D.py`, `turtleND.py` and `vector3D.py`; `turtlend` 0.1.0 is now the
  single source. The three modules here are re-exports, so
  `proteusPy.turtle3D`, `proteusPy.turtleND`, `proteusPy.vector3D` and the
  top-level names keep resolving and no caller changes. `turtlend>=0.1.0` is a
  new main dependency. Verified before and after: 289 tests pass, and the
  coordinates of three built disulfides, `build_residue` and a 300-step
  `TurtleND` walk are identical to nine decimal places. `proteusPy.vector3D`
  sets the `turtlend.vector3D` logger to `ERROR`, which keeps zero-vector
  warnings quiet as before.

  This also picks up three `Turtle3D` fixes made in `turtlend`. `orient` left
  the `Position` property stale, `ResetTape` raised `TypeError`, and
  `orient_at_residue` raised `AttributeError`. Nothing in this repo called
  those paths.

- **API docs regenerated.** The pdoc site under `docs/` dated from 2026-05-28.
  It had no `turtleND` page, kept pages for five modules that no longer exist
  (`Disulfide`, `DisulfideList`, `DisulfideClass_Constructor`, `data`,
  `version`), and had no pages for ten newer ones. `Residue.html` and
  `ProteusPyWarning.html` were committed in lowercase, so the index's links to
  them returned 404 on GitHub Pages. The `turtle3D`, `turtleND` and `vector3D`
  pages document the re-exported classes in full and link to the `turtlend`
  API docs. `make docs` now skips `rcsb_viewer`, a `panel serve` app that
  needs the `viz` group to import. The README's `Disulfide` link now points
  at `DisulfideBase.html#Disulfide`.

  The pdoc pages for the three modules now document re-exports and are nearly
  empty. The API documentation needs a separate refresh that points at the
  [turtlend docs](https://flux-frontiers.github.io/turtlend/).

- **The `kg` Poetry group is gone** (`kgrag_priv` sweep item 50, phase 1).
  It held `doc-kg` and `pycode-kg`, tools this repo runs but never imports. Under the fleet's
  "tools are global" rule a tool is installed once with `uv tool` and is
  never a dependency of the repo; 20 of 22 clones were carrying their own
  copy, and every copy was a lock entry that drifted on each release.
  `scripts/pre-commit-hook.sh` now resolves `pycodekg` and `dockg` from
  `PATH`, falling back to a `.venv` copy. Both were `-x`-guarded against a
  venv path, so after this removal they would have skipped silently
  forever.

- **`ruff` floor raised from `>=0.4.0` to `>=0.15`** (`kgrag_priv` sweep item
  49, tier 1). Every fleet lock already installs 0.15, so the old floor meant
  nothing. proteusPy declares no `<0.16` cap, unlike most of the fleet, and
  none was added here -- the lock resolves 0.16.8.

- **Fleet dependencies current:** `pycode-kg` floor 0.27.0 -> 0.27.1, and the
  lock moves `kgmodule-utils` 0.21.0 -> 0.22.0. `pytest` floor 8.0 -> 9.0.3,
  the fleet's floor.

- **README** gains a version badge and an APA citation alongside the BibTeX
  entries.

### Removed

- **FileTreeKG.** `ftree-kg` leaves the `kg` Poetry group, the pre-commit
  hook no longer builds or snapshots a `.filetreekg` index, and the four
  committed `.filetreekg` snapshots, their `.gitignore` rules and
  `analysis/filetreekg_analysis.md` are deleted. The repository's code and
  documents are still indexed by PyCodeKG and DocKG.

## [0.100.3] - 2026-09-18

### Changed

- **Data release published.** The `data-v1.0` GitHub Release now carries
  `PDB_all_ss.pkl`, `PDB_SS_ALL_LOADER.pkl` and `PDB_SS_SUBSET_LOADER.pkl` as
  assets, closing the gap #43 opened. `DATA_RELEASE_SHA256` in
  `proteusPy/ProteusGlobals.py` is populated with the real checksums (was
  empty placeholders); verified by fetching all three into a clean directory
  and confirming each downloads and checksum-verifies. The four small
  consensus/metrics files (`SS_consensus_class_32.pkl`,
  `SS_consensus_class_oct.pkl`, `binary_class_metrics.pkl`,
  `octant_class_metrics.pkl`) are restored as ordinary git blobs in both
  `proteusPy/data/` and `data/`, sourced from a local build that matches the
  repo's own `PDB_all_ss.pkl` vintage (February 2025); the full test suite
  (272 tests) and the `Load_PDB_SS(subset=True)` path both pass against them.
- **`makefile`**: `PDB_SS_SUBSET_LOADER.pkl` removed from `TRACKED_PKL`. At
  ~14 MB it is a `DATA_ASSETS` release asset like its two siblings, not a
  small git blob -- `pyproject.toml`'s wheel `exclude` list already agreed,
  and committing it was tripping `check-added-large-files` (`--maxkb=1000`).
  Added to `.gitignore` alongside its two `DATA_ASSETS` siblings.

- **Formatting sweep.** `ruff format` and `ruff check --fix` run over the
  tree at the 100-column line length `pyproject.toml` already declares, so the
  new CI lint job passes from its first run. 41 files under `benchmarks/`,
  `programs/`, `tests/`, `data/`, `viewer/` and `proteusPy/` are reflowed; the
  AST of every one was compared against `master` and only
  `programs/compare_class_disulfides.py` differs, where pyupgrade replaced
  `typing.Dict` with `dict` and dropped the coding cookie. No behaviour
  changes. The code blocks in `docs/disulfide_schematic_README.md` and the
  README were reflowed to match.
- **`.pre-commit-config.yaml`** pins `ruff-pre-commit` at v0.16.0, the
  version Poetry resolves, instead of v0.9.10. The two had drifted far enough
  apart that the hook enforced rules the newer ruff has retired (UP038), so a
  tree that passed `poetry run ruff check` still failed at commit time. The
  hook id follows the rename to `ruff-check`.
- **`.gitignore`** now excludes `**/.agentkg/`, matching the other fleet
  repos. The AgentKG conversational memory is private to a checkout and its
  SQLite files grow every session.

- **Large `.pkl` files are now GitHub Release assets rather than git-lfs objects.**
  The disulfide database (`PDB_all_ss.pkl`, 457 MB) and the prebuilt loaders
  (`PDB_SS_ALL_LOADER.pkl`, 490 MB; `PDB_SS_SUBSET_LOADER.pkl`, 14 MB) are
  published as assets on a dedicated data release and fetched on demand, the
  arrangement quiltwright uses for its quilts. Release-asset downloads are
  unmetered, whereas a single `git clone` of the lfs-tracked database consumed
  the entire monthly lfs bandwidth quota — and in practice the repository's lfs
  objects are no longer retrievable at all (the server answers `410 Object does
  not exist`), so every `.pkl` in the tree had become a dangling pointer.

  The assets hang from a dedicated tag (`DATA_RELEASE_TAG`, currently
  `data-v1.0`) rather than from each version tag: the database is rebuilt only
  when the extractor reruns, so a patch release does not have to re-upload
  ~950 MB.

- **`Load_PDB_SS()` now downloads the prebuilt loader instead of rebuilding it.**
  On a first run it fetches the loader asset directly — 14 MB for
  `subset=True`, against the 457 MB master list and the minutes of filtering
  the rebuild used to cost. Passing `percentile` still bootstraps from the
  master list, since those cutoffs have to be applied while filtering, and any
  download failure falls back to the old rebuild path.

- **Google Drive is now a fallback, not the primary source.** `SS_LIST_URL` is
  still consulted if the release asset cannot be fetched, so a botched upload or
  a yanked release does not strand anyone. `gdown` is imported lazily, only on
  that path.

- **`pyproject.toml` converted to PEP 621**, matching the rest of the fleet.
  Metadata that only Poetry read (`name`, `version`, `description`, `readme`,
  `authors`, `license`, `keywords`, `classifiers`, dependencies, extras,
  scripts, urls) now lives under `[project]` and `[project.optional-dependencies]`
  instead of `[tool.poetry]`; `[tool.poetry]` keeps only what has no PEP 621
  equivalent (`packages`, `include`, `exclude`). `license = "BSD"` becomes the
  SPDX identifier `license = "BSD-3-Clause"` with `license-files = ["LICENSE"]`,
  replacing the ambiguous `License :: OSI Approved :: BSD License` /
  `License :: Other/Proprietary License` classifier pair PyPI currently shows
  with an unambiguous `License-Expression` in the wheel metadata. Dependency
  version pins (`colorama = "0.4.6"`) become PEP 508 strings
  (`"colorama==0.4.6"`); the `viz3d` and `all` extras (identical sets) move to
  `[project.optional-dependencies]`. The built wheel and sdist were diffed
  against a build from before this change: the only metadata differences are
  the license fields, the added `Programming Language :: Python :: 3` and
  `:: 3.13` classifiers (3.13 was already in `requires-python`; the wheel
  simply hadn't declared it), and `extra == "viz3d" or extra == "all"`
  becoming two separate `Requires-Dist` lines per PEP 621's per-extra form
  (same resolution). `twine check` passes on both artifacts, and installing
  the wheel into a clean venv still imports `proteusPy`.
- **`[tool.poetry.group.kg]` floors raised**: `doc-kg` 0.22.0 -> 0.26.0,
  `pycode-kg` 0.23.1 -> 0.27.0, `ftree-kg` 0.14.0 -> 0.16.0, matching current
  PyPI. `poetry install --with kg` resolves and all three import cleanly.

- **Git LFS is gone from the repository.** `.gitattributes` still routed
  `*.ipynb`, `*.whl` and `*.mp4` through LFS, and GitHub no longer serves any
  of this repo's LFS objects, so a plain `git clone` aborted at checkout. The
  three LFS rules are dropped and the 19 LFS-tracked files recommitted as
  ordinary blobs: 16 notebooks byte-identical to their LFS objects, two with
  outputs cleared (`DisulfideDatabaseAnalysis.ipynb` 43.9 MB to 12 KB,
  `ss_stats.ipynb` 15.8 MB to 15 KB), and `data/PDB_SS_classes_master2.csv`,
  which every checkout had held as three lines of pointer text. A fresh clone
  now checks out without git-lfs; checking out a commit from before this
  change still needs `GIT_LFS_SKIP_SMUDGE=1`.
- **`scripts/pre-commit-hook.sh`** runs the quality checks first, and rebuilds
  the KG indices and saves snapshots only with `PROTEUSPY_SNAPSHOT=1` on the
  default branch. A per-commit snapshot keyed itself on a tree that was never
  the committed one. `PROTEUSPY_SKIP_SNAPSHOT=1` gates only the snapshot.
- **`release.yml`** moves `upload-artifact` and `download-artifact` from v4 to
  v7 and v8, off the deprecated Node 20 runtime.

### Added

- **`.github/workflows/ci.yml` and `.github/workflows/release.yml`**, adapted
  from the doc_kg templates. CI runs on pushes and pull requests to `master`
  with three jobs: `ruff format --check` plus `ruff check`, the pytest suite,
  and a wheel smoke test that builds the package with `poetry build`, installs
  it into an empty venv, and imports it, so a wheel missing a data file or a
  dependency fails here rather than on a user's machine. Release fires on
  `v*` tags, builds once, creates the GitHub Release with `release-notes.md`
  as the body, and publishes the same artifacts to PyPI. The README "Testing"
  badge now points at `ci.yml`.

- **`proteusPy/data_fetch.py`** — `fetch_data_file()`, `data_asset_url()` and
  `sha256_file()`, all re-exported from the package. A download is streamed to a
  `.part` file, checked against the sha256 recorded in `DATA_RELEASE_SHA256`, and
  only then moved into place, so an interrupted transfer cannot leave a truncated
  pickle where the loader expects a whole one. Covered by
  `tests/test_data_fetch.py`, which serves a throwaway HTTP server in place of
  the release and touches neither the network nor the real data directory.

- **`make data-assets` / `make data-checksums`** — upload the three large files
  to the data release, and regenerate the checksum table to paste into
  `ProteusGlobals.py`. `make data-restore` re-adds the small `.pkl` files as
  ordinary git blobs, refusing to commit a leftover lfs pointer in their place.

- The docker image targets now fetch `viewer/data/PDB_SS_ALL_LOADER.pkl` from
  the release instead of expecting to find it in the tree.

- **`.github/PULL_REQUEST_TEMPLATE.md`** — the repository had no pull request
  template. This one follows the house style the existing PRs already use: lead
  with why and the evidence for it, then the changes, then a test plan that
  leaves a box unchecked for anything that could not be verified and says why.
  Its checklist names the repository's actual tripwires — the `[Unreleased]`
  changelog section, `check-added-large-files`, and the five surfaces that carry
  the version number.

### Fixed

- **`programs/DisulfideCluster.py`, `programs/DisulfidePruner.py`** imported
  `proteusPy.proteusGlobals`; the module is `ProteusGlobals`. macOS's
  case-insensitive filesystem hid the mismatch, and ruff there classified the
  import as first-party. On the Linux CI runner the file does not resolve, so
  ruff sorted it as third-party and I001 failed, and the scripts themselves
  would have raised `ModuleNotFoundError`.

### Security

- **`poetry.lock`**: tornado 6.5.7 -> 6.5.9, closing Dependabot alerts 159,
  160 and 161 (GHSA-wwv5-g3v4-889x, GHSA-8423-8fgw-73vq, GHSA-mpf4-983q-p7j4:
  cookie attribute injection, multipart memory amplification, and an
  event-loop stall from urlencoded body parsing). tornado is not a direct
  dependency; bokeh and the jupyter stack pull it in through the optional
  `viz` and `jupyter` groups, so `pip install proteusPy` is unaffected. Only
  the tornado entry in the lock changed.

### Removed

- **`.github/workflows/pytest.yml`**, superseded by `ci.yml`, and
  **`.github/publish-to-pypi.yml`**, which lived outside `workflows/` and so
  never ran; `release.yml` replaces it.

- **`.pkl` tracking in `.gitattributes`**, along with the `.pkl` pointers
  themselves. Their lfs objects are gone from the server, so what remained in
  the tree was 130-byte pointer text under a `.pkl` name — worse than absence,
  since the loader would try to unpickle it instead of fetching the real file.
  The small files (`SS_consensus_class_*.pkl`, `*_class_metrics.pkl`, and the
  subset loader) belong in git as plain blobs; re-add them from a working copy
  that has the real files with `make data-restore`.

- **27 `.pycodekg` snapshots** whose key names no commit in the repository,
  written by the old per-commit hook, and their manifest entries.


## [0.100.2] - 2026-09-08

Documentation and repository maintenance only. No library code changed in this
release: nothing under `proteusPy/` differs from v0.100.1, and no runtime
dependency moved. The release exists so that PyPI, which renders `README.md` as
the project long description and cannot have it edited in place, stops
advertising the Springer chapter as "in press."

### Fixed

- **`scripts/rebuild-kg.sh`** — the script called `pycodekg build-lancedb`, a
  subcommand retired along with LanceDB, so `bash scripts/rebuild-kg.sh` failed
  outright on its second step. The sqlite-vec equivalent is `build-index`,
  which takes the same `--repo`/`--wipe` flags. Repository tooling only; not
  part of the distributed package.

### Changed

- **`CITATION.cff`** — added the Springer chapter under `references:` so GitHub's "Cite this repository" panel and downstream citation tooling surface it alongside the software. `preferred-citation` is unchanged and still points at the JOSS paper, which remains the right way to cite the package itself. CFF 1.2.0 has no book-chapter reference type, so the entry uses `type: generic` with `collection-title` for the series (Methods in Molecular Biology), `volume`/`volume-title` for the book, and `section` for the chapter. Validated against the CFF 1.2.0 JSON schema.
- **`README.md`** — the Springer book chapter is **published**, so the Announcement and Publications sections no longer say "in press." Both now cite the chapter itself rather than the book: *Structural Analysis of Disulfide Bonds in the RCSB Protein Data Bank Using proteusPy*, pp. 15–32 in *Functional Disulphide Bonds: Methods and Protocols*, 2nd ed., ed. P. J. Hogg, Methods in Molecular Biology vol. 3016 (Springer US, 2026), DOI `10.1007/978-1-0716-5158-2_2`. The previously used `10.1007/978-1-0716-5158-2` is the *book* DOI and does not resolve to the chapter; it is now shown separately as the SpringerLink book link alongside the print (978-1-0716-5157-5) and eBook (978-1-0716-5158-2) ISBNs. `docs/suchanek_disulfide_chapter_2026.pdf` is relabelled from "pre-publication PDF" to the author's accepted manuscript, since a version of record now exists.
- **Chapter number.** Both README citations name chapter 2, initially inferred from the DOI suffix `_2` and the page range and since confirmed by the author against his copy.
- **`pyproject.toml`, `poetry.lock`** — fleet packages relocked to current PyPI versions as part of the dependency-currency sweep queued 2026-08-20: `doc-kg` 0.22.0, `pycode-kg` 0.23.1, `ftree-kg` 0.14.0, with `kgmodule-utils` 0.18.0 arriving as a transitive resolution. These live in the optional `kg` Poetry group, which is dev-only and never ships in the wheel, so `pip install proteusPy` is unaffected.
- **`.pre-commit-config.yaml`** — added a top-level `exclude: '^old/'`. The archived `old/` directory was tripping `check-yaml` and `debug-statements`, which ruff's own config already excludes it from.
- **`.gitignore`** — dropped the stale `lancedb/` rules under `.pycodekg`, `.dockg` and `.filetreekg`, which named a path nothing produces since the fleet's sqlite-vec migration, and added the previously uncovered `.dockg/vectors.sqlite` to match its siblings.

## [0.100.1] - 2026-08-21

### Added

- **`backbone_loader.py`** — new module providing `BackboneLoader` and `BackboneResidue` for parallel extraction of backbone φ/ψ/ω dihedral angles from PDB files. `BackboneLoader` uses a `multiprocessing.Pool` (same pattern as `DisulfideExtractor_mp`) to parse every `pdb*.ent` file in a directory; results are a flat `list[BackboneResidue]`. `BackboneResidue` is a dataclass whose attribute interface (`phi`, `psi`, `omega`, `residue_name`, `chain_id`, `seq_pos`, `pdb_id`, `secondary_structure`) is consumed directly by WaveRider's `BackboneAngleList.from_proteuspy()`. Secondary structure is annotated from PDB HELIX/SHEET records (H/E/U); terminal residues carry `math.nan` so WaveRider's `.valid()` filter can exclude them before manifold fitting. Both classes are exported from the top-level `proteusPy` namespace.
- **`tests/test_backbone_loader.py`** — 17 unit tests covering: N/C-terminal NaN invariants, angle range bounds (−180, 180], secondary structure code validity, WaveRider duck-type interface, α-helix φ/ψ clustering near ideal (−60°/−40°), and graceful empty-result on missing PDB ID.

- **`README.md`** — added Announcement section highlighting the Springer Nature book chapter (in press, 2026) with accurate statistics: 158,965 disulfide bonds across 35,367 filtered structures from 38,214 RCSB entries, binary/octant classification scheme. Added GitHub release badge. Removed stale WaveRider section (extracted to flux-frontiers/WaveRider). Fixed `qt5viewer` → `qt5_viewer` endpoint name. Updated Contributing → Contact/Reporting section to reflect maintenance-mode status. Updated BibTeX version to 0.100.1.
- **`CITATION.cff`** — added so GitHub's "Cite this repository" button works, carrying the Zenodo concept DOI (`10.5281/zenodo.11148440`) with the JOSS paper as `preferred-citation`.

### Changed

- **`DisulfideExtractor_mp.py`** — added `venv` as a valid `--forge` option; when selected, the update destination resolves to `<project_root>/.venv/lib/python3.12/site-packages/proteusPy/data`, enabling use with local virtual environments alongside the existing miniforge3/mambaforge paths.
- **KG packages moved from `[extras]` to Poetry dependency group** (`pyproject.toml`) — `doc-kg`, `pycode-kg`, and `ftree-kg` are private GitHub-hosted packages that PyPI forbids as declared extras. They are now declared under `[tool.poetry.group.kg.dependencies]` (optional). Install them in a development environment with `poetry install --with kg`; a plain `pip install proteusPy` or `poetry install` skips them as before. Minimum versions raised to `doc-kg ≥ 0.18.2`, `pycode-kg ≥ 0.20.0`, `ftree-kg ≥ 0.9.0`.
- **`.gitignore`** — ignore `.pycodekg/vectors.sqlite` and `.filetreekg/vectors.sqlite`; these are regenerable KG vector indices that should not be tracked.

### Fixed

- **`DisulfideExtractor_mp.py`** — eliminated logging noise during multiprocessing extraction. Worker processes now receive a pool initializer (`_worker_log_init`) that calls `logging.disable(logging.CRITICAL)`, preventing parser errors/warnings from child processes from leaking to the console. Root logger is now configured file-only (no `RichHandler`) and `disable_stream_handlers_for_namespace("proteusPy")` is called on startup to silence any stream handlers attached by module-level code.
- **Security advisories resolved** — updated pinned dependency versions to eliminate known CVEs:
  - `gdown` ≥ 5.2.2 (CVE-2026-40491)
  - `Pillow` ≥ 12.3.0 (CVE-2026-25990, CVE-2026-40192, CVE-2026-42308, CVE-2026-42310, CVE-2026-42311, plus the 12.3.0 batch: heap OOB writes in `ImageCmsTransform.apply()` / `Image.paste()` / `ImageFilter.RankFilter`, decompression-bomb bypasses in the font and GD loaders, JPEG2000 and EPS DoS)
  - `Requests` ≥ 2.33.0 (CVE-2024-47081, CVE-2026-25645)
  - `python-multipart` ≥ 0.0.27 (CVE-2026-42561; transitive via `mcp`)
- **Dependabot alerts cleared across all dependency groups** — two exact pins were transitively holding back vulnerable packages and have been relaxed:
  - `notebook` `7.2.2` → `≥7.5.6` (jupyter group). The exact pin forced `jupyterlab >=4.2.0,<4.3`, stranding JupyterLab at 4.2.7 with four open advisories (XSS via `overrides.json`, XSS in the image viewer, PluginManager lock-rule bypass, unenforced extension allowlist). Now resolves to notebook 7.6.1 / JupyterLab 4.6.2.
  - `panel` `1.5.3` → `≥1.8.0` (viz group). The exact pin forced `bokeh >=3.5.0,<3.7.0`, stranding Bokeh at 3.6.3. Now resolves to panel 1.9.3 / Bokeh 3.9.2.
  - Lockfile refresh additionally advances `mistune` 3.3.4, `soupsieve` 2.9.1, `setuptools` 83.0.0, `mcp` 2.0.0, `torch` 2.13.0, `starlette` 1.3.1, `tornado` 6.5.7, and `requests` 2.34.2, clearing their respective advisories. Runtime dependencies are unchanged — only the optional `jupyter` and `viz` groups moved.
- **DOI badge** (`README.md`) — the Zenodo badge image (`zenodo.org/badge/575657091.svg`) returned 502 to every reader: GitHub proxies README images through camo, Zenodo rate-limits camo, and camo serves the 429 back as a 502. Replaced with a shields.io static badge, which renders through the proxy. The badge also linked to `10.5281/zenodo.13241499`, the version DOI for v0.96.31 (August 2024), pinning every citation two years back; repointed to the concept DOI `10.5281/zenodo.11148440`, and added the same DOI to the `@software` BibTeX entry.

### Removed

- **`kg` extra removed from `pyproject.toml`** — the `pip install proteusPy[kg]` extra is no longer available for PyPI installs (see Changed above). Use `poetry install --with kg` for local development.
- **`old/pyproject.toml` deleted** — a stale setuptools-based manifest for v0.98.41.dev2 (last touched January 2025) that pinned `Pillow==11.0.0`. Nothing referenced it — the live project has been Poetry-based for several releases — but Dependabot scans every file named `pyproject.toml` and it was the sole source of ten Pillow advisories. The sibling archives (`pyproject.toml.sav`, `.poetry`, `.setuptools`) are untouched; their extensions keep them out of Dependabot's scan.
- **GitHub release badge** (`README.md`) — the 21 releases were orphaned by the 2026-05-28 history squash, which deleted their tags, so their source tarballs and asset URLs both 404'd. All 21 remain permanently archived on Zenodo with DOIs; the badge is dropped since it otherwise renders "no releases or repo not found".

## [0.99.62] - 2026-04-10

### Added

- **`docs/suchanek_disulfide_chapter_2026.pdf`** — completed Springer book chapter on disulfide bond geometry and the proteusPy analysis methodology. The chapter is now finished and the final PDF is included in the repository.
- **ManifoldModel baseline in MNIST benchmark** (`mnist_manifold_architecture.py`) — `ManifoldModel` (zero-parameter, pure-geometry classifier) is now included as a named architecture entry alongside the neural models. Uses `run_trial_sklearn()` path; reports intrinsic dimensionality and noise-suppression percentage. `ManifoldModel` is skipped in the parameter-efficiency table (0 params) but participates in the winner comparison with the label "Uses ZERO learned parameters — pure manifold geometry".
- **`.claude/settings.json`** — Claude Code project settings file.
- **`.pre-commit-config.yaml`** — pre-commit configuration adapted from `pycode_kg`: standard file hygiene (`pre-commit-hooks` v5.0.0), `poetry check --lock`, and `ruff` + `ruff-format`. Resolves the missing-config error that blocked commits when the codekg pre-commit hook invoked `pre-commit run`.

### Fixed

- **Apple BLAS float32 overflow in local PCA** (`digits_manifold_architecture.py`, `digits_manifold_knn.py`, `mnist_manifold_architecture.py`) — covariance matrix computation now casts centered neighbors to `float64` and uses `np.einsum("ij,ik->jk", …)` instead of `centered.T @ centered`. Prevents silent numerical overflow on Apple Silicon where Apple BLAS accumulates float32 products into a float32 accumulator, producing `inf` / `NaN` eigenvalues.
- **`np.nan_to_num` after `StandardScaler`** (`digits_manifold_architecture.py`, `mnist_manifold_architecture.py`) — constant-valued pixels (std = 0) produce `NaN` after division by zero in `StandardScaler.fit_transform()`; clamped to zero before casting to `float32`.
- **Numerically stable loss + gradient clipping in MNIST neural models** (`mnist_manifold_architecture.py`) — all Keras models now use `from_logits=True` (fused log-softmax, avoids log(≈0) on Metal GPU) and `clipnorm=1.0` via a shared `_compile()` helper. Previously separate `model.compile()` calls with `"sparse_categorical_crossentropy"` (implying pre-normalised softmax) could overflow on Apple Metal float32.
- **PCA float64 promotion for cross-validation folds** (`digits_manifold_architecture.py`) — `pca_fold.fit_transform` and `pca_fold.transform` now receive `X.astype(np.float64)` to prevent the same Apple BLAS overflow inside scikit-learn's PCA matmul.

### Changed

- **`tensorflow` upgraded to 2.18.0; `tensorflow-metal` upgraded to 1.2.0** (`pyproject.toml`) — `tensorflow` moves from 2.16.2; `tensorflow-metal` moves from 1.1.0 (previously optional extra) into the `ml` dependency group as a required peer of TensorFlow 2.18 on Apple Silicon.
- **`ftree-kg` switched to local develop path** (`pyproject.toml`) — dependency now resolves from `../ftreekg` with `develop = true` instead of the upstream git remote, enabling in-place edits during active development.
- **Removed `metal` extras entry** (`pyproject.toml`) — `tensorflow-metal` is now a direct `ml` group dependency; the separate `[extras.metal]` group and its entry in `[extras.all]` have been removed.

### Removed

- **`turtlend_package/`** — entire in-tree package (source, tests, and docs) removed. The `TurtleND`, `Turtle3D`, `ManifoldWalker`, and `ManifoldModel` implementations have been extracted to [flux-frontiers/WaveRider](https://github.com/flux-frontiers/WaveRider); the in-tree copies are no longer needed.
- **`waverider_missions/`** — mission logs, story arc, glossary, chapter drafts (ch1–ch5, interlude), and supporting notes removed. Content migrated to [flux-frontiers/WaveRider](https://github.com/flux-frontiers/WaveRider).
- **`docs/waverider/article/`** — LaTeX source, compiled PDF, auxiliary files, and figures for the WaveRider arXiv manuscript removed (now maintained in the WaveRider repo).
- **`docs/manifold_observer/manifold_observer.md`**, **`docs/manifold_walker_spec/`** — specification documents removed (superseded by the extracted package documentation).

### Added

- **`benchmarks/canonical_tests/report_generator.py`** — automated PDF + Markdown report generator for canonical benchmark runs. Reads a JSON results file, aggregates per-architecture statistics (mean/std accuracy, loss, wall time, parameter count, efficiency), embeds the result figure, and emits provenance-rich reports covering manifold discovery tables, per-class intrinsic dimensionality, architecture comparison, and key findings. Supports MNIST, CIFAR-10, CIFAR-100, Digits, and Iris via `--all` batch mode.
- **Canonical benchmark reports** — generated PDF and Markdown reports for all four datasets: MNIST (`mnist_report.md/.pdf`), CIFAR-10 (`cifar10_report.md/.pdf`), CIFAR-100 (`cifar100_report.md/.pdf`), and Digits (`digits_report.md/.pdf`), each including experimental setup, manifold discovery statistics, per-class intrinsic dimensionality, architecture comparison table, and key findings.

### Fixed

- **`digits_manifold_architecture.py` / `mnist_manifold_architecture.py`** — removed dead `d = max(intrinsic_dim, n_classes)` assignments in `build_pca_intrinsic_dim_model()` (and `build_manifold_observer_model()` in MNIST); the computed value was never used downstream, so the lines were pure dead code.
- **`digits_manifold_architecture.py`** — removed unused `sklearn_names` variable from `plot_results()`.

### Changed

- **WaveRider references** updated throughout README, docs, and benchmarks to point to the new [flux-frontiers/WaveRider](https://github.com/flux-frontiers/WaveRider) repository.

- **WaveRider arXiv manuscript** (`docs/waverider/article/waverider_arxiv.tex`) — relocated from `docs/waverider/` to `docs/waverider/article/`; updated Introduction to justify intrinsic-dimensionality claims with the actual discovery mechanism: local PCA cumulative-variance threshold (τ) applied per data point, with forward references to Algorithm 1 (`\label{alg:walker}`) and §3.2 (`\label{sec:manifoldwalker}`); corrected the noise-fraction figures per dataset (71–83% for UCI Digits, 98.8–99.3% for CIFAR-10; previously misstated as ">99%" for both). Added "Intrinsic dimensionality estimation" paragraph in Related Work covering TwoNN (Facco et al. 2017), participation ratio, and PCA-elbow methods. Added bibliography entries for Facco et al. 2017 (TwoNN estimator) and Pope et al. 2021 (intrinsic dimension of images), cited for corroboration.

- **`pepys_manifold_explorer.py` — TwoNN fix**: corrected sign error in `twonn_id()` — formula now returns `len(mu) / sum(log(mu))` (positive), fixing negative intrinsic-dimensionality estimates.
- **`pepys_manifold_explorer.py` — NaN-safe MRR plot**: `make_figure()` filters `NaN` values from `mrrs` before calling `max()`, preventing crash when some MRL checkpoints yield no valid retrievals.
- **`pepys_manifold_explorer.py` — use `DEFAULT_MODEL` for query embedding**: `main()` now passes `DEFAULT_MODEL` instead of `args.model` to `embed_local()`, ensuring query and corpus embeddings always use the same model.
- **Removed stale Pepys benchmark artefacts**: deleted `benchmarks/pepys_small_embeddings.json`, `benchmarks/pepys_small_results.json`, and `benchmarks/pepys_small_results.png` (superseded by the full-corpus run); updated `benchmarks/pepys_manifold_results.json` and `.png` with results from the corrected run.
- **Removed `benchmarks/pepys/tests/`**: deleted the entire test sub-package (`__init__.py`, `conftest.py`, and nine test modules) that targeted the now-removed `DiaryKG`/`DiaryTransformer` in-explorer code paths; no replacement needed as that logic lives in `pepys_embedder.py`.

### Added

- **`pepys_embedder.py`** — standalone multi-process ingestion pipeline: parses a pipe-delimited diary file, applies temporally diverse subsampling, and embeds via `sentence-transformers` (`nomic-ai/nomic-embed-text-v1`) using `multiprocessing.Pool` (one worker per CPU core, each loading the model independently). Produces a JSON cache compatible with `pepys_manifold_explorer.py`. Replaces the in-explorer `--init` flow.
- **`nlp_ingestion_workflow.md`** — full pipeline documentation covering all four stages: raw-text parse (`pepys_proper_parse.py`), NLP enrichment (`DiaryTransformer` — spaCy diversity clustering + sentence-transformers segmentation + YAML TopicClassifier), multi-process embedding (`pepys_embedder.py`), and manifold analysis (`pepys_manifold_explorer.py`).
- **Claude Code memory** — `feedback_nlp_principles.md` records the project's NLP-first principle: prefer `sentence-transformers` / HuggingFace locally, minimise inference API calls.

### Changed

- **`pepys_manifold_explorer.py` — cache-only reader**: removed all embedding/ingestion code (`--init`, `--diary`, `--model`, `--max-chars` args, `embed_local()` call, partial-checkpoint logic). Explorer now requires a pre-built cache from `pepys_embedder.py`; prints the exact command if no cache is found.
- **`pepys_manifold_explorer.py` — temporal sampling on cache load**: `--n` now applies `temporally_sample()` against the full cached corpus, guaranteeing the subset spans the entire 1660–1669 arc rather than head-slicing.
- **Renamed** `benchmarks/pepys/COMPLETE_TECHNICAL_ARTICLE.md` → `personal_agent_pipeline_article.md` and `COMPLETE_TECHNICAL_ARTICLE_internal.md` → `personal_agent_pipeline_article_internal.md` to reflect their source (personal_agent pipeline research).

- **Pepys benchmark enriched embeddings** (`pepys_embeddings.json`) — precomputed nomic-embed-text-4k embeddings for the full Pepys diary corpus, cached for reproducible benchmark runs.
- **Pepys benchmark results** (`pepys_manifold_results.json`) — manifold flight metrics (MRL retrieval, ManifoldWalker path, observer heights/curvatures) from the enriched-corpus run.
- **5 new Pepys query topics** — Church/religion, Travel/locations, Money/finance, Social gathering, and Emotion/personal feelings added to `PEPYS_QUERIES` for broader semantic coverage of the diary corpus.
- **`_NumpyEncoder`** in `pepys_manifold_explorer.py` — custom `json.JSONEncoder` subclass that serialises numpy scalar and array types, preventing `TypeError` when saving results that include numpy integers/floats.

### Changed

- **`pepys_manifold_explorer.py` — enriched embedding format**: `parse_diary()` now prepends `entry_type | category |` to each diary entry before embedding, so topic-level signal from `pepys_enriched_full.txt` is preserved in the embedding space. Comment lines (`#`) and blank lines are now silently skipped.
- **`ManifoldModel` constructor** — `n_neighbors` parameter renamed to `k_graph` in all benchmark call-sites (`nomic_manifold_explorer.py`, `pepys_manifold_explorer.py`).
- **`ManifoldModel.set_position()`** → **`ManifoldModel.fly_to()`** — updated `pepys_manifold_explorer.py` to use the renamed positioning method.
- **`ManifoldObserver` constructor** — simplified from `ManifoldObserver(mm._graph, mm._geometries)` to `ManifoldObserver(mm)` in `pepys_manifold_explorer.py`.
- **Observer path API** — `flight_obs["mean_height"]` / `flight_obs["mean_curvature"]` replaced by averaging over raw `flight_obs["heights"]` / `flight_obs["curvatures"]` lists, matching the updated `observe_path()` return schema.
- **Code formatting** (`nomic_manifold_explorer.py`, `pepys_manifold_explorer.py`) — Black-style line-length fixes throughout; no logic changes.

- **`ManifoldObserver.observe_path()`** — "pen-down view from above": given a walker's traced node path, the observer measures per-hop height (reconstruction error from the local tangent plane) and curvature (principal angle between consecutive tangent subspaces), returning a structured dict that summarises the full trajectory from one dimension above.
- **`disulfide_manifold_flight.py`** benchmark — canonical end-to-end demonstration of manifold flight through the 5D disulfide torsional space (χ₁–χ₅) using the full proteusPy database (175 277 bonds). Selects the two most-distant **octant-class** centroids as origin and destination (the finest-grained, most distant landmarks in the hierarchy), flies the graph with `ManifoldWalker`, records per-hop class membership at all four hierarchy levels (binary/quadrant/sextant/octant), and feeds the path to `ManifoldObserver.observe_path()`.
- **`disulfide_flight_visualizer.py`** — post-run visualisation: trajectory plots, curvature/height profiles, class-boundary crossing charts.
- **`disulfide_flight_results.json` / `.png` / `_report.md`** — artefacts from the first full-database flight run (k=20, τ=0.9, w=0.8, 200-step budget, 992 s elapsed).
- **`mlp_expand_first.py`** benchmark — "expand-first" MLP architecture comparison baseline against `ManifoldModel` on structured biological data.
- **`nomic_manifold_explorer.py`** benchmark — intrinsic dimensionality analysis of nomic-embed-text-v1 embeddings (PCA elbow, Participation Ratio, TwoNN estimator) at all MRL checkpoints (64–768 D) with MRR@10 retrieval quality comparison.
- **WaveRider arXiv manuscript** (`docs/waverider/waverider_arxiv.tex` / `.pdf` / `_draft.md`) — full paper describing the four-layer WaveRider geometric ML stack: TurtleND → ManifoldWalker → ManifoldModel/ManifoldObserver.

### Changed

- **`ManifoldModel.fly_toward()`** — added `patience` parameter (default 5). With sparse graphs a greedy step can move sideways; `patience` lets the walker continue past brief non-improving detours rather than terminating at the first stall.
- **`pyproject.toml`** — extended pytest `--ignore` list to cover `turtlend_package/` so its tests do not run in the main test suite.
- **`.gitignore`** — added `proteusPy/data/PDB_SS_ALL_LOADER.pkl` to avoid committing the large binary loader cache.

### Fixed

- Added missing BSD/Flux-Frontiers header blocks to `manifold_observer.py`, `manifold_model.py`, `manifold_walker.py`, `turtleND.py`, and `disulfide_tree.py`.


---

## [v0.99.50] - 2026-03-23

### Overview

This release introduces the complete **WaveRider geometric ML stack** — a four-layer framework for manifold-aware machine learning that operates without learned parameters. The central thesis: *the manifold IS the model*. Real data occupies a low-dimensional manifold embedded in a high-dimensional ambient space (71–99% of dimensions are noise). WaveRider discovers that manifold, navigates it, classifies within it, and — with the new ManifoldObserver — sees its global topology from one dimension above.

### Added

- **`ManifoldObserver`** (Layer 3a) — An (N+1)-dimensional geometric observer that hovers above the N-dimensional data manifold. By extending the subject TurtleND's orthonormal frame by one dimension via QR, the observer gains the manifold normal — a literal vantage point above the surface. From there it can measure curvature (principal angles between neighboring tangent subspaces), height fields (reconstruction error from local tangent planes), global topology, and classify points by direct projection rather than graph search. What the ManifoldModel discovers by walking, the ManifoldObserver sees at a glance.
- **`tree_visualizer`** — Visualization utilities for `DisulfideTree`: `text_tree` (ASCII), `png_tree` (matplotlib), `tree_3d` (interactive PyVista). All three exported from the top-level namespace.
- **`ManifoldModel`** (Layer 3) — Zero-parameter geometric classifier. Builds a manifold-weighted knowledge graph via local PCA (SVD), classifies via graph-walk + tangent-space voting. No learned weights; the graph, local bases, and eigenvalue field *are* the model.
- **`ManifoldWalker` / `ManifoldAdamWalker`** (Layer 2) — Riemannian-approximate gradient descent. Each step: KNN → local PCA → project gradient onto tangent plane → eigenvalue-weighted step. Adam variant replaces eigenvalue weighting with momentum + adaptive LR in global coordinates so momentum survives frame reorientations.
- **`TurtleND`** (Layer 1) — N-dimensional generalization of Turtle3D. Carries position **p** ∈ ℝᴺ and an N×N orthonormal frame. All rotations are Givens rotations; QR re-orthonormalization prevents frame drift.
- **`graph_reasoner`** — `KnowledgeGraph`, `SemanticEdge`, and steering strategies (`GradientSteering`, `TargetSteering`, `ExplorationSteering`) underpinning ManifoldModel navigation.
- **WaveRider documentation** — `docs/waverider/waverider_stack_summary.md` (algorithmic reference for all four layers) and `docs/manifold_observer/manifold_observer.md` (mathematical treatment of the extrinsic observer construction).
- **CIFAR-10, Iris, MNIST, Digits benchmarks** with TensorBoard logging. CIFAR-10: `PCA→30D + ManifoldModel (τ=0.85)` achieves 32.5% accuracy with zero learned parameters.
- **KGRAG integration** — CodeKG, DocKG, FileTreeKG indices built and snapshotted at this version (22,575 code nodes / 87.7% docstring coverage; 2,315 doc nodes / 96.6% semantic coverage).

### Changed

- Migrated build backend from `setuptools` to `poetry-core>=2.0.0`.
- `tensorflow-metal` moved to optional `[metal]` extra.
- `pyvista >=0.44.0` with `extras = ["jupyter"]`; `trame-vtk >=2.0.0` replaces `trame-jupyter-extension`.
- `doc-kg`, `code-kg` as native Poetry git deps; `ftree-kg` as local path editable dep.
- CI updated to `poetry install --with dev`, `actions/checkout@v4`, `setup-python@v5`; now also triggers on pull requests.
- Ruff enforced across `proteusPy/`, `benchmarks/`, `tests/`, `turtlend_package/`; zero violations.
- `Optional[X]` modernised to `X | None` throughout the new ML stack.

### Fixed

- Removed unused `DATA_DIR` import in `DisulfideExtractor_mp.py`.
- Fixed `"pandas.DataFrame"` string annotation in `DisulfideVisualization.py`.
- Renamed ambiguous `l` → `left_vec` / `v` in `turtleND.py` and architecture benchmarks.
- Removed unused local variables across `DisulfideLoader`, `disulfide_tree`, `manifold_observer`, `tree_visualizer`.

## [v0.99.40] - 2026-03-23

### Changed

- Ruff linting extended to `benchmarks/`, `tests/`, and `turtlend_package/`; all directories now clean.
- `turtlend_package/src/` synced with current `proteusPy/` sources (`turtleND`, `manifold_model`, `manifold_walker`, `turtle3D`).
- `turtlend_package/benchmarks/` synced with latest benchmark scripts including TBLogger, plotting, and metal-detection fixes.
- `turtlend_package/benchmarks/results/cifar10_manifold_model_results.json` updated with latest run.
- `turtlend_package/tests/` synced with corrected basis-shape assertions.
- Ruff `[tool.ruff.lint.per-file-ignores]` extended to cover `benchmarks/*.py` and `turtlend_package/` for intentional E402 bootstrap patterns and F401 re-exports.

### Fixed

- E741 ambiguous variable `l` in list comprehensions in `cifar10_manifold_architecture.py` and `mnist_manifold_architecture.py` → renamed to `v`.
- Removed stale `turtlend_package.tar.gz` binary from repo.

## [v0.99.40] - 2026-03-23 (initial)

### Added

- `ManifoldModel` — zero-parameter geometric classifier using local PCA, manifold-weighted knowledge graphs, and graph-walk voting for classification. Supports fly-mode manifold navigation.
- `TurtleND` — N-dimensional turtle for manifold traversal, underpinning `ManifoldModel` navigation.
- `ManifoldWalker` — manifold-aware graph traversal and path-finding.
- `graph_reasoner.py` — `KnowledgeGraph` and `SemanticEdge` primitives used by `ManifoldModel`.
- CIFAR-10 and Iris benchmarks for `ManifoldModel` vs. Euclidean KNN across PCA dimensionalities and tau values, with TensorBoard logging to `runs/`.
- Full KGRAG integration: CodeKG, DocKG, and FileTreeKG indices built and snapshotted at v0.99.40 (baseline: 22,575 code nodes / 87.7% coverage, 2,315 doc nodes / 96.6% coverage, 465 file-tree nodes).
- `[tool.codekg]`, `[tool.dockg]` configuration sections in `pyproject.toml`.

### Changed

- Migrated build backend from `setuptools` to `poetry-core>=2.0.0`; all metadata moved to `[tool.poetry]`.
- `doc-kg` and `code-kg` declared as native Poetry git dependencies; `ftree-kg` as local path editable dep.
- `tensorflow-metal` moved to optional `[metal]` extra to unblock cross-platform installs.
- `pyvista` aligned with `code_kg` reference: `>=0.44.0` with `extras = ["jupyter"]`; `trame-jupyter-extension` replaced by `trame-vtk = ">=2.0.0"`.
- `param`, `plotly` version pins relaxed to `>=` constraints matching `code_kg`.
- Optional extras reorganised: `viz3d`, `kg`, `metal`, `all`; dev deps aligned with `code_kg` (`ruff`, `mypy`, `pre-commit`, `detect-secrets`, `pylint`).
- `Optional[X]` type annotations modernised to `X | None` throughout `ManifoldModel`.
- Ruff linting configured (`[tool.ruff]`) and codebase cleaned to zero violations.

### Fixed

- Removed unused `DATA_DIR` import in `DisulfideExtractor_mp.py` (shadowed by local redefinition).
- Fixed `"pandas.DataFrame"` string annotation → `"pd.DataFrame"` in `DisulfideVisualization.py`.
- Renamed ambiguous variable `l` → `left_vec` in `turtleND.py`.
- Removed unused local variables (`res`, `sg_cutoff`, `ca_cutoff`, `child_base`) across `DisulfideLoader`, `disulfide_tree`.
- Trailing whitespace and percent-format style issues cleaned across multiple modules.

## [v0.99.35] - 2025-4-26

### Added

- ``DisulfideEnergy`` class to decompose the disulfide torsional strain calculations using the standard calculation and also the equation used by Hogg et al. in their Allosteric Disulfide Bond paper. @TODO refactor ``Disulfide`` to use this class rather than the currently built-in energy functions.
- Moved several notebooks into the **examples/** directory.
-

### Changed

- Added ``rich`` text formatting to the logging functions, yielding more attractive log messages.
- Cleaned up the global logging/file handling in ``logger_config.py``.
- Enhanced the ``DisulfideLoader.summary()`` function for readability.

### Fixed

- Low level bug with global logger which caused duplicate log messages.
- Turned on translation to center of mass for visualization to center each disulfide.

### Issues

- ``Disulfide.spin()`` only works under MacOS. Throws a plotter error under Windows.
-

## [v0.99.34] - 2025-04-02

### Added

- statistical calculations for classes in DisulfideClass_Analysis.py, writes the .pkl to the appropriate dir. The .csv metrics file is saved under $PDB/data.
- ``DisulfideClassGenerator.py``. This new class manages all aspects of the generation
  of disulfide structures that represent the overall envelope of structures accessible
  to a given structural class consensus disulfide. For instance, if a binary class
  (00000b) has a consensus structure of chi1-chi5 +/- five degrees it can generate the
  243, (3^5) structures and calculate statistics for this 'tree'.
- ``display_class_disufides`` entrypoint added. This utilizes the new class to display a given
  disulfide class in a separate window using the ``DisulfideList.display_overlay()`` function.
- ``hexbin_plot`` entrypoint added. This program creates 3D interactive plots showing dihedral angle correlations between left-handed and right-handed disulfides.
- ``proteusPy.DisulfideBase.Disulfide.TorsionEnergyKJ`` property and calculation to use Hogg's DSE potential function.
- Enhanced ``DisulfideLoader`` to accept a percentile cutoff. This then calculates proper Ca and Sg distance cutoffs and applies them to the master disulfide list upon instantiation. This obviates the need for explicit Ca and Sg cutoffs.

### Changed

- ``DisulfideClass_Analysis.py`` now creates the binary and octant torsion metrics
  files needed for the new ``DisulfideClassGenerator`` class. These are needed upon
  class instantiation and are bundled into the package. Note that the octant class
  metrics file will be dependent on the overall cutoff used during the program run.
  I typically use 0.04, which generates 329 overall consensus structures.
- Removed explicit ca and sg cutoffs from ``DisulfideLoader.Load_PDB_SS()``. Now
  it uses percentile only.

### Fixed

- class string calculation was flipped.
- ``DisulfideLoader`` cutoff values weren't propagating properly
- continued catching small bugs

## [v0.99.33] - 2025-03-05

### Fixed

- a few small issues with testing under Linux
- Makefile tweaks

## [v0.99.32] - 2025-03-05

### Added

- disulfide_schematic.py which has two functions for creating schematic
drawings of Disulfides in various styles:
  - ``create_disulfide_schematics()``
  - ``create_disulfide_schematic_from_model()``
  - test function in the tests/ directory
  - script endpoint: proteusPy.create_disulfide_schematics

### Fixed

- Finished refactoring for ``DisulfideIO.py``
- Corrected parameter order in ``DisulfideBase.DisulfideList.display_overlay()``
- Corrected the ``.screenshot()`` function to work correctly on Windows.
- Corrected Makefile installation target to install from the wheel, not repo

## [v0.99.31] - 2025-2-23

### Added

- ``DisulfideList.Average_Sg_Distance`` property
- Disulfide List info added to the ``rcsb_viewer.py`` info pane

### Fixed

- ``rcsb_viewer.py`` - refactored for new ``DisulfideVisualization`` classes.
- Pushed to both DockerHub and GitHub repositories.
-

## [v0.99.3] - 2024-2-22

### Added

- Stronger type checking across many functions
- Additional error checking for slicing lists
- Several new Unittests

### Changed

- Refactored both ``Disufulfide`` and ``DisulfideList`` and moved plotting and statistics into new classes ``DisulfideVisualization`` and ``DisulfideStats``.
- Simplification and unification of accessing Disulfides via class strings
- Generalized Disulfide class creation, can create up to 26-fold classes now.

### Fixed

- DisulfideList.AverageConformation now uses a circular mean function to correctly handle the nature of -180 - 180 degree dihedral angle averaging.

## [v0.99.1.dev0] - 2024-2-07 unreleased

### Added

- Disulfide.spin() - Spin the disulfide about the Y axis.
- Test_DisplaySS.py - Unittest improvements.

### Changed

- Completely rewrote ``DisulfideClass_Constructor`` methods that generate the binary and octant class strings for simplicity.
- The new ``DisulfideClass_Constructor.get_segment()`` is a more general version of ``DisulfideClass_Constructor.get_eighth_quadrant()``.

## [v0.98.5] - 2024-1-23

### Added

- static method ``DisufideClass_Constructor.class_string_from_dihedral()`` - return the binary or octant class string for a single or array of dihedrals.
- properties ``Disulfide.binary_class_string`` and ``Disulfide.octant_class_string``
- ``DisulfideLoader.sslist_from_class()`` - now uses the index value for a specific disulfide that matches the classID from the TorsionDF dataframe. This allows for direct access to the DisulfideList containing the Disulfides via ``loader[index]``, which is significantly faster than looking up via ``loader[disulfide_name]``.

### Changed

- vectorized binary and octant class string construction
- added binary and octant class strings to the master ``loader.TorsionDF`` DataFrame.
- Rewrote ``programs/DisulfideClass_Extractor.py`` to use the index-based address scheme described above. This resulted in about a 20x speedup in the program!

## [v0.98.4] - 2024-1-17

### Added

- ``DisulfideList.plot_distances()``
- ``DisulfideList.plot_deviation_histograms()``
- Added the ability to access disulfide class strings directly through ``DisulfideLoader`` with indexing.

### Changed

- ``Load_PDB_SS(verbose=True)`` now calls ``loader.describe()`` to print statistics for the database
- Optimized ``DisulfideList.create_deviation_dataframe()``.
- Moved various class plotting routines into ``DisulfideLoader`` class.
- Cleaned up ``DisulfideClasses.py``

## [v0.98.3] - 2024-1-12

### Added

- ``DisulfideExtractor_mp.py`` moved into the package as a callable module.

  ``proteusPy.DisulfideExtractor`` from command line will launch the program

- Incorporated consensus structures into the ``DisulfideClass_Constructor`` object. This presumes these have been generated. The consensus structures are created through the program ``DisulfideClass_Analysis.py``.

### Changed

- Corrected an error in ``DisulfideLoader`` that failed to initialize the torsion dataframe properly after filtering.
- Change to setup.py - 2q7q_seqsim.csv was not being included

### Fixed

- Sg_distance was not being calculated with ``Disulfide.build_yourself()``
- phi and psi were not correctly populating in the torsion dataframe.
- There was a subtle error in the ``DisulfideLoader`` initialization that led to internal database inconsistencies after filtering. This has been corrected.

## [v0.98.2] - 2024-12-30

### Added

- ``qt5viewer.py`` moved into the package as a callable module.

``proteusPy.qt5viewer`` from command line will launch the program

### Changed

- logging cleanup in ``DisulfideLoader.py`` and ``DisulfideList.py``.
- ongoing documentation tweaks, cleanup

## [v0.98.1] - 2024-12-30

### Added

- qt5viewer.py moved into the package as a callable module

``proteusPy.qt5viewer`` from command line will launch the program

### Changed

- moved to Python 3.12

## [v0.98] - 2024-12-24

### Added

- Dynamic resolution for the rcsb_viewer List view.

### Changed

- ``DisulfideList`` code optimization

## [V0.97.17] - 2024-11-30

### Added

- Additional work on rcsb_viewer.py
- Automation scripts for Docker builds

## [V0.97.16] - 2024-11-22

### Added

- One can now access a disulfide by name directly from the loader with:

  ```
    pdb = Load_PDB_SS()
    ss = pdb["2q7q_75D_140D"]
  ```

  In prior versions one would need to use the loader.get_by_name() function.

### Removed

- Removed the ``programs/rcsb_viewer.py`` program. The viewer now lives only in the ``viewer`` directory and can be invoked directly from the command line with:

```console
$panel serve ~/repos/proteusPy/viewer/rcsb_viewer.py --show
```

## [V0.97.15] - 2024-11-10

### Added

- Unified the disulfide viewers such that the rcsb_viewer.py program will work either stand-alone or in Docker.
- Added workflows to build the Docker images on GitHub and Docker Hub
- Made pyqt5 an optional install, pip install proteusPy[pyqt5] adds it back.

## [V0.97.11]

### Added

- Renderers:
  - Docker image for the pyVista renderer. This lives under proteusPy/viewer and is deployed on Docker hub under ``egsuchanek/rcsb_viewer``.
Launch with: ``docker -d -p 5006:5006 egsuchanek/rcsb_viewer:latest. Works under MacOSX and Linux.
  - The standalone Panel-based version lives in ``proteusPy/programs/DBViewer.py``. Launch with: ``panel serve path_to_DBViewer.py --autoreload &``
  - PyQt5 version. This lives in ``proteusPy/programs/QT5Viewer.py``. It is the most advanced version, but I'm unable to build under Linux. My intent was to deploy this via Docker, but can't get PyQt5 to build currently.

- ``DisulfideList.center_of_mass`` - returns the ``Vector3D`` center of mass for the list.
- ``DisulfideList.translate()`` - adds the input ``Vector3D`` object from the list, destructively modifying the coordinates. Used primarily in rendering functions to center the list at ``Vector3D([0,0,0])``.
- ``Disulfide.translate()`` - translates the input Disulfide by the input ``Vector3D``.

### Issues

- I cannot get the QT5 viewer to build under linux. The pyQt5 library won't install.

## [V0.97.10]

### Added

- Disulfide QT5 viewer development, improvement
- ``DisulfideList.display()`` added to provide a summary of the input DisulfideList
- Additional analytics

### Fixed

- Analysis of the PDB entry files revealed yet another parsing issue. There are many structures that contain disulfides referring to themselves, ie 25A-25A. These had not been caught in any prior release and were revealed while I was working on the filtering code.

## [v0.97.9] - 2024-10-07

### Added

Created a Disulfide viewer using pyQt5 library. This program is under programs/viewer.py. It's basic, but provides an easy way to visualize disulfides within the database. The single checkbox toggles between individual disulfide, or overlaid. The latter shows all of the disulfides for the given protein entry, overlaid onto a common coordinate system. I continue to tweak the code, but the core is stable.

## [v0.97.8] - 2024-09-16

### Added

There have been many internal changes to the package since the official release. I list the most relevant below:

- Completely re-wrote the PDB parser, removing the dependency on my Biopython fork. This has led to great improvements in the overall Disulfide extraction process.
- Implemented multi-processing for the Disulfide_Extractor program. It's possible to extract disulfides from over 37,000 PDB files in under 3 minutes on my 2024 M3 Max MacBook Pro, using 14 cores. This process initially took over 1.5 hours!
- Implemented Octant (8-fold) class construction.
- Implemented bond angle and bond distance ideality calculations in order to intelligently extract high-quality disulfides from the database.
- Implemented dynamic DisulfideLoader creation from the master SS list extracted by the DisulfideExtractor.py program.

### Deprecated

- All Biopython references will be ultimately removed.

## [v0.96.31] - 2024-08-06

### Added

- Bump release of ProteusPy with core functionalities corresponding to JOSS paper.
- Publication of JOSS paper

## [v0.96.3] - 2024-07-18

### Added

- Initial release of ProteusPy with core functionalities.
