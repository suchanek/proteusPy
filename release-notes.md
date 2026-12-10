# Release Notes -- v0.102.0

> Released: 2026-12-10

`DisulfideTree` now places every disulfide under classes that contain it. The
tree runs binary > quadrant > octant; the sextant tier, which could not nest,
is no longer part of it. The sextant classification itself stays.

## What changed

**The tree nests.** The old tree ran binary > quadrant > sextant > octant and
chose each class's parent from the center angle of its segments. That works
only when the finer base is a multiple of the coarser one. The 60 degree
sextant segments straddle both the 90 degree quadrant edges and the 45 degree
octant edges, so on the 5,000-bond subset 66% of the bonds sat under a quadrant
class that was not their own, and 59% under a wrong sextant class. With bases
2, 4 and 8, every bond sits under its own class at each tier, and a class's
occupancy is the sum of its children's.

**Sextant classes are still here.** `classify_angles(angles, 6)`,
`DisulfideClassManager` and the loader's sextant classes work as before.

**Security.** `poetry.lock` is updated for 39 Dependabot alerts in
filelock, soupsieve, tornado and pylint. No dependency floor changes, so an
existing environment should upgrade filelock and soupsieve itself.

**Citation.** The README and `CITATION.cff` cite the Springer chapter by its
final title.

## Upgrading

Run `pip install -U proteusPy filelock soupsieve`. Code that reads
`tree.levels["sextant"]`, looks up tree nodes whose key ends in `s`, or calls
`parent_class_id` with `"sextant"` must change: an octant class's parent is now
a quadrant class. Octant classes are one level higher, so `max_depth=3` reaches
them in `text_tree`, `png_tree` and `tree_3d`.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
