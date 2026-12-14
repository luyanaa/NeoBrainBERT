"""Cross-corpus governance policy shared by offline ingest and the streaming producer.

Patient/subject leakage is a *governance* property, not a shard-format one:
the decision rules (which datasets are evaluation-only, which subjects are
held out, how a subject's identity is canonicalized across corpora, and how
the train/validation split is assigned) must be identical regardless of which
code path writes the bytes.  ``CorpusGovernancePolicy`` is that single
definition; both :func:`neobert.eeg.ingest.ingest_records` and the streaming
producer route every record through it *before* any bytes reach a writer.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

from .benchmark import expand_heldout


def canonical_subject_id(record: Any, aliases: Optional[Mapping[str, str]] = None) -> str:
    """Canonical subject identity: ``{dataset}:{subject}``, lowercased dataset.

    Sources may override with ``record.canonical_subject_id`` when they know
    a cross-corpus identity (e.g. same patient in TUAB and TUEV).
    ``aliases`` then collapses known duplicate identities — subjects that
    appear in two corpora under different ids — onto one canonical id so
    val-assignment and budgets treat them as one person.
    """
    if getattr(record, "canonical_subject_id", None):
        canonical = str(record.canonical_subject_id)
    else:
        canonical = f"{str(record.dataset_id).lower()}:{record.subject_id}"
    if aliases:
        canonical = aliases.get(canonical, canonical)
    return canonical


def stable_val_assignment(canonical_subject: str, val_fraction: float) -> bool:
    """Deterministic subject-level val assignment: sha256 of the canonical id.

    No run-to-run randomness and no dependence on source iteration order.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    digest = hashlib.sha256(canonical_subject.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < val_fraction


def _normalise_aliases(groups: Any) -> dict[str, str]:
    """Build a redirect map from alias group configuration.

    Accepts either a list of groups (each group a list of equivalent
    canonical ids; the first entry becomes canonical) or a direct
    ``{alias: canonical}`` mapping.
    """
    redirect: dict[str, str] = {}
    if groups is None:
        return redirect
    def root(uid):
        path = []
        while uid in redirect:
            path.append(uid)
            uid = redirect[uid]
        for item in path:
            redirect[item] = uid
        return uid

    if isinstance(groups, Mapping):
        groups = [(target, alias) for alias, target in groups.items()]
    for group in groups:
        if isinstance(group, str):
            raise ValueError("alias group must be a list of subject IDs")
        members = list(map(str, group))
        for member in members[1:]:
            first, other = root(members[0]), root(member)
            if first != other:
                redirect[other] = first
    return {key: root(key) for key in redirect}


def patient_exclusions(config, section, sources):
    """A dataset-level holdout never proves cross-release patient disjointness."""
    from pathlib import Path
    import os

    rules = dict(config.get("governance") or section.get("governance") or {})
    deps = rules.get("dataset_dependencies", {})
    files = rules.get("patient_exclusion_manifests", {})
    disabled = set(rules.get("disabled_benchmarks", ()))
    excluded = set()
    for spec in sources:
        if not isinstance(spec, Mapping) or not spec.get("enabled", True):
            continue
        dataset = str(spec.get("dataset_id", spec.get("name", ""))).lower()
        required = set(deps.get(dataset, {}).get("requires_patient_exclusion_for", ()))
        if dataset.startswith(("tuh_tueg", "tueg")):
            required.update(("tuab", "tuev"))
        for benchmark in sorted(required - disabled):
            if benchmark not in files:
                raise ValueError(f"{dataset} requires {benchmark} patient exclusion manifest "
                                 "or explicit governance.disabled_benchmarks")
            path = Path(os.path.expandvars(str(files[benchmark]))).expanduser()
            patients = {line.strip() for line in path.read_text().splitlines()
                        if line.strip() and not line.lstrip().startswith("#")}
            if not patients:
                raise ValueError(f"empty {benchmark} patient exclusion manifest")
            for uid in patients:
                patient = uid.split(":", 1)[-1]
                if not patient or ":" in patient:
                    raise ValueError(f"invalid {benchmark} patient identifier")
                excluded.add(f"{dataset}:{patient}")
                excluded.add(f"{benchmark}:{patient}")
    return excluded


@dataclass
class CorpusGovernancePolicy:
    """Leakage-prevention and split-assignment policy for one pretraining campaign.

    ``heldout_datasets`` is *expanded* through the code-owned registry
    (:func:`neobert.eeg.benchmark.expand_heldout`): configuration can only add
    exclusions, never remove the ones NeuralBench evaluates on.  With
    ``skip_heldout`` true, any heldout record is dropped by the caller before
    writing; otherwise the writer's fail-closed guard still raises if one
    reaches the train split — defense in depth.
    """

    heldout_datasets: Optional[Iterable[str]] = None
    heldout_subject_ids: Iterable[str] = ()
    skip_heldout: bool = True
    val_fraction: float = 0.0
    subject_alias_groups: Any = None

    datasets: frozenset = field(init=False)
    subjects: frozenset = field(init=False)
    aliases: dict = field(init=False)

    def __post_init__(self) -> None:
        self.datasets = frozenset(expand_heldout(self.heldout_datasets))
        self.aliases = _normalise_aliases(self.subject_alias_groups)
        heldout = {str(s) for s in self.heldout_subject_ids}
        heldout.update(target for key, target in self.aliases.items()
                       if key.partition(":")[2] in heldout or key.partition(":")[0] in self.datasets)
        self.subjects = frozenset(heldout | {self.aliases.get(uid, uid) for uid in heldout})
        self.val_fraction = float(self.val_fraction or 0.0)

    def canonical_subject(self, record: Any) -> str:
        return canonical_subject_id(record, self.aliases)

    def is_heldout(self, record: Any) -> bool:
        """True when the record must never enter pretraining train *or* val."""
        if str(record.dataset_id).lower() in self.datasets:
            return True
        canonical = self.canonical_subject(record)
        return canonical in self.subjects or str(record.subject_id) in self.subjects

    def is_val(self, record: Any) -> bool:
        """Stable per-subject validation assignment (subject-granular split)."""
        if self.val_fraction <= 0.0:
            return False
        return stable_val_assignment(self.canonical_subject(record), self.val_fraction)

    def writer_kwargs(self) -> dict:
        """Keyword arguments for :class:`ShardWriter` construction.

        The writer receives the *expanded* dataset set and the subject list so
        its fail-closed guard matches the producer's routing decisions exactly.
        """
        return {
            "heldout_datasets": self.datasets,
            "heldout_subject_ids": self.subjects,
            "skip_heldout": self.skip_heldout,
        }

    def fingerprint(self) -> str:
        """One immutable content hash of everything the policy decides.

        Offline ingest, the streaming producer, acquisition catalogs and
        published corpus snapshots must agree on the *same* governance; the
        fingerprint travels in ingest reports and corpus metadata so a drift
        between writer paths is detectable instead of silent (P0-4).
        """
        import json as _json

        payload = _json.dumps(
            {
                "datasets": sorted(self.datasets),
                "subjects": sorted(self.subjects),
                "aliases": sorted(self.aliases.items()),
                "skip_heldout": bool(self.skip_heldout),
                "val_fraction": float(self.val_fraction),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
