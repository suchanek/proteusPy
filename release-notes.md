# Release Notes -- v0.103.0

> Released: 2026-12-10

Every disulfide now has its own node in `DisulfideTree` and in the graph
`graph_from_disulfides` builds. Bonds that differ only by chain used to share
one. This changes how you look up a bond.

## What changed

**Chains are part of a bond's key.** Both graphs named a bond by its PDB id and
residue numbers, so the same bond in two chains of a structure was one node. In
the full database, 8,701 of 175,277 bonds had no node of their own. The key is
now the database id, such as `2q7q_75D_140D`.

**Snippets work on a single bond.** `DisulfideTree.snippet` raised
`AttributeError` when given a real disulfide. It now returns the bond's
torsions, energy and classes.

**The repository is smaller.** Dead files are gone, and the links printed in the
Methods in Molecular Biology chapter and the JOSS paper work again. The
installed package holds the same files as before.

**turtlend 0.1.2 is the floor**, up from 0.1.1.

## Upgrading

Run `pip install -U proteusPy`. Code that looks up a bond by the old key, such
as `1egs_24_84`, must add the chains: `1egs_24A_84A`.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
