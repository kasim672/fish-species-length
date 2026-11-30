"""Text prompts for zero-shot BioCLIP.

BioCLIP was trained with taxonomic strings of the form
"a photo of Animalia Chordata Actinopterygii <order> <family> <genus> <species>."
and also with scientific-name and common-name captions. The templates below follow that
usage. Class text embeddings are the L2-normalised mean over all templates.

Each class is described by a ``Taxon``. Missing ranks are skipped. When only a scientific
name is known, the taxonomic string falls back to the higher ranks that are present.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

RANKS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")

# Template name -> format string. Fields: {taxonomic}, {scientific}, {common}.
TEMPLATES: Dict[str, str] = {
    "taxonomic": "a photo of {taxonomic}.",
    "taxonomic_common": "a photo of {taxonomic}, {common}.",
    "scientific": "a photo of {scientific}.",
    "common": "a photo of {common}.",
    "catch": "a photo of a caught fish, {scientific}.",
}


@dataclass(frozen=True)
class Taxon:
    scientific: str
    common: Optional[str] = None
    kingdom: str = "Animalia"
    phylum: str = "Chordata"
    class_: str = "Actinopterygii"
    order: Optional[str] = None
    family: Optional[str] = None
    genus: Optional[str] = None
    species: Optional[str] = None  # epithet only

    def taxonomic(self) -> str:
        parts = [self.kingdom, self.phylum, self.class_, self.order, self.family, self.genus, self.species]
        parts = [p for p in parts if p]
        genus_species = self.scientific
        # If genus and species are not given separately, append the full scientific name.
        if not (self.genus and self.species):
            return " ".join(parts + [genus_species]) if genus_species not in parts else " ".join(parts)
        return " ".join(parts)


def taxon_from_dict(d: dict) -> Taxon:
    kw = dict(d)
    if "class" in kw:
        kw["class_"] = kw.pop("class")
    if "scientific" not in kw:
        kw["scientific"] = " ".join(x for x in (kw.get("genus"), kw.get("species")) if x)
    return Taxon(**kw)


def class_prompts(taxon: Taxon, templates: Sequence[str] = tuple(TEMPLATES)) -> List[str]:
    """Prompts for one class. Templates that need a missing common name are skipped."""
    fields = {"taxonomic": taxon.taxonomic(), "scientific": taxon.scientific, "common": taxon.common}
    out = []
    for t in templates:
        fmt = TEMPLATES[t]
        if "{common}" in fmt and not taxon.common:
            continue
        out.append(fmt.format(**fields))
    return out
