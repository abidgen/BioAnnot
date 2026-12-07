"""Report sections for the report-only evidence sources (plan Steps 2–3).

One generic renderer for status envelopes (``{"status", "data"}``) keeps the
statuses visibly distinct — ``not_profiled`` never looks like
``observed_zero``, and neither looks like a failure — and each source adds only
its own body. The cBioPortal co-alteration view is its own small renderer (the
Pathway Matrix is built for provenance tiers, not p-values/ORs per cell).

None of these sections feeds the priority score; each says so.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Callable

STATUS_TEXT = {
    "ok": ("ok", "data available"),
    "observed_zero": ("zero", "measured — none found"),
    "unavailable": ("na", "no record in this source"),
    "not_profiled": ("np", "not covered by this source's assay"),
    "skipped": ("na", "turned off for this run"),
    "failed": ("fail", "fetch failed — will retry next run"),
    "refused": ("fail", "model declined — left for review"),
}

CSS = """
.ev-badge{display:inline-block;font-size:11px;padding:1px 7px;border-radius:9px;margin-left:6px;vertical-align:middle}
.ev-ok{background:#dff3e4;color:#1d6b35}.ev-zero{background:#e8eef9;color:#244a8f}
.ev-na{background:#eee;color:#555}.ev-np{background:#fff4d6;color:#7a5a00}
.ev-fail{background:#fde2e1;color:#9b1c1c}
.ev-note{font-size:12px;color:#666;margin:4px 0}
.ev-table{border-collapse:collapse;font-size:12px;margin-top:6px}
.ev-table th,.ev-table td{border-bottom:1px solid #e5e5e5;padding:3px 8px;text-align:left}
.ev-table tr.flag td{background:#fff8e1;font-weight:600}
.ev-sub{font-size:12px;font-weight:600;margin-top:8px}
"""


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return esc(value)
    return f"{v:.{digits}g}" if abs(v) < 1e-3 and v != 0 else f"{v:.{digits}f}"


def badge(status: str) -> str:
    css, text = STATUS_TEXT.get(status, ("na", status))
    return f"<span class='ev-badge ev-{css}' title='{esc(status)}'>{esc(text)}</span>"


def table(headers: list[str], rows: list[list[Any]], flags: list[bool] | None = None) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join(
        f"<tr{' class=flag' if flags and flags[i] else ''}>"
        + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
        for i, row in enumerate(rows))
    return f"<table class='ev-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def envelope_section(title: str, env: dict | None, body: Callable[[dict], str]) -> str:
    """A source section: title + status badge + (when data exists) its body."""
    if not env:
        return ""
    status, data = env.get("status", "unavailable"), env.get("data") or {}
    reason = f"<p class='ev-note'>{esc(env.get('reason'))}</p>" if env.get("reason") else ""
    content = body(data) if data and status not in ("failed", "refused") else ""
    return (f"<div class='section'><h3>{esc(title)}{badge(status)}</h3>"
            f"<p class='ev-note'>Report only — not used in the priority score.</p>"
            f"{reason}{content}</div>")


# ── per-source bodies ────────────────────────────────────────────────────────

_TYPE_LABELS = {"MUTATION_EXTENDED": "Mutation",
                "COPY_NUMBER_ALTERATION": "Copy number (HOMDEL/AMP)"}


def _pct(freq) -> str:
    return "—" if freq is None else f"{freq * 100:.1f}%"


def _cbioportal(d: dict) -> str:
    by_type = d.get("by_alteration_type") or {}
    scope = ("profiled for every alteration type" if len(by_type) > 1
             else "profiled")
    out = (f"<p>Any alteration in <b>{d.get('altered', 0)}</b> of "
           f"<b>{d.get('profiled', 0)}</b> patients {scope} ({_pct(d.get('frequency'))}) "
           f"— study <code>{esc(d.get('study'))}</code>. "
           "Patients not profiled are excluded from the denominator.</p>")
    if len(by_type) > 1:
        rows = [[esc(_TYPE_LABELS.get(t, t)), str(v.get("altered", 0)),
                 str(v.get("profiled", 0)), _pct(v.get("frequency"))]
                for t, v in by_type.items()]
        out += table(["Alteration type", "Altered", "Profiled", "Frequency"], rows)
    return out


def _lineage_row(label: str, s: dict) -> list:
    if not s or not s.get("n"):
        return [esc(label), "0", "—", "—", "—"]
    ci = s.get("ci95_mean")
    ci_txt = f"[{fmt(ci[0], 2)}, {fmt(ci[1], 2)}]" if ci else "n too small"
    return [esc(label), str(s["n"]), fmt(s["mean"], 2), ci_txt,
            f"{s['fraction_dependent'] * 100:.0f}%"]


def _depmap(d: dict) -> str:
    rows = [_lineage_row(f"Disease lineage ({', '.join(d.get('lineage_labels') or [])})",
                         d.get("disease_lineage")),
            _lineage_row("All other lineages", d.get("other_lineages"))]
    ce = ("<p class='ev-note'><b>DepMap common-essential</b> — broadly required by "
          "cells, so likely no therapeutic window.</p>" if d.get("common_essential") else "")
    return (f"<p class='ev-note'>{esc(d.get('definition'))} · release "
            f"{esc(d.get('release'))}</p>"
            + table(["Group", "Cell lines", "Mean effect", "95% CI of mean", "Dependent"], rows)
            + ce + f"<p class='ev-note'>Relevance for this target's modality "
            f"({esc(d.get('modality_class'))}): {esc(d.get('essentiality_relevance'))}</p>")


def _chembl(d: dict) -> str:
    direct = d.get("direct_target_evidence") or {}
    summary = direct.get("summary") or {}
    out = []
    if d.get("note"):
        out.append(f"<p class='ev-note'>{esc(d['note'])}</p>")
    if summary.get("n_records"):
        props = direct.get("physicochemical_properties") or {}
        rows = [[esc(c["molecule_chembl_id"]), esc((props.get(c["molecule_chembl_id"]) or {})
                                                   .get("name")), fmt(c["pchembl_value"], 2),
                 esc(c["standard_type"]), "homology" if c["homology_assigned"] else "direct"]
                for c in summary["top_compounds"]]
        out.append(f"<p>{summary['n_compounds']} compounds, best pChEMBL "
                   f"{fmt(summary['best_pchembl'], 2)} ({summary['direct_records']} direct, "
                   f"{summary['homology_records']} homology-assigned records).</p>"
                   + table(["Compound", "Name", "pChEMBL", "Type", "Target assignment"], rows))
    related = d.get("related_antigen_evidence") or []
    for rel in related:
        r = rel.get("relationship") or {}
        rows = [[esc(x.get("name") or x.get("molecule_chembl_id")), esc(x.get("max_phase")),
                 esc(x.get("mechanism_of_action"))] for x in rel.get("drugs") or []]
        out.append(f"<div class='ev-sub'>Related antigen: {esc(r.get('antigen'))} "
                   f"(this gene {esc(r.get('relationship'))} it) — not evidence about "
                   f"this gene's own druggability</div>"
                   + (table(["Drug", "Max phase", "Mechanism"], rows) if rows else
                      "<p class='ev-note'>No drugs found.</p>"))
    return "".join(out)


def _trial_block(ev: dict, heading: str) -> str:
    if not ev:
        return ""
    labels = "; ".join(f"“{esc(q['query'])}”: {esc(q['label'])}" for q in ev.get("queries", []))
    rows = [[esc(s.get("nct_id")), esc(s.get("title")), esc(", ".join(s.get("phases") or [])),
             esc(s.get("status")), esc(s.get("sponsor"))] for s in ev.get("studies", [])[:15]]
    return (f"<div class='ev-sub'>{heading}</div><p class='ev-note'>{labels}</p>"
            + (table(["NCT ID", "Title", "Phase", "Status", "Sponsor"], rows) if rows else
               "<p class='ev-note'>No matching studies.</p>"))


def _trials(d: dict) -> str:
    related = d.get("related_antigen_evidence") or {}
    rel_names = ", ".join(r.get("antigen", "") for r in related.get("relationships", []))
    return (_trial_block(d.get("direct_target_evidence") or {}, "Trials naming this gene")
            + _trial_block(related, f"Trials naming the related antigen {esc(rel_names)} "
                                    "(kept separate from this gene)"))


_SURFACE_FIELDS = (
    ("membrane_localization", "Membrane localization"),
    ("extracellular_accessibility", "Extracellular accessibility (topology)"),
    ("tissue_protein_expression", "Tissue protein expression — HPA IHC, normal tissue"),
    ("verified_surface_expression", "Verified surface expression — CSPA mass spectrometry"),
)


def _ctx(c: dict) -> str:
    parts = [c.get("tissue"), c.get("cell_type_or_line"), c.get("disease")]
    desc = c.get("sample_description")
    if desc and desc != c.get("disease"):
        parts.append(f"source description: {desc}")
    kind = c.get("sample_type")
    return esc(" · ".join(p for p in parts if p)) + (f" <b>[{esc(kind)}]</b>" if kind else "")


def _obs_table(obs: list[dict]) -> str:
    rows = [[esc(o.get("source")), esc(o.get("source_version")), esc(o.get("source_id")),
             esc(o.get("assay")), esc(o.get("reliability")), esc(o.get("value", "")),
             _ctx(o.get("context") or {})] for o in obs]
    return table(["Source", "Version", "ID", "Assay", "Reliability", "Value", "Context"], rows)


def _surface_field(name: str, env: dict) -> str:
    status, data = env.get("status", "unavailable"), env.get("data") or {}
    reason = f"<p class='ev-note'>{esc(env.get('reason'))}</p>" if env.get("reason") else ""
    head = ""
    if name == "extracellular_accessibility" and data.get("topology_class"):
        dom = data.get("extracellular_domain")
        head = (f"<p>Topology: <b>{esc(data['topology_class'])}</b>"
                + ("" if dom is None else f" — extracellular domain: <b>{'yes' if dom else 'no'}</b>")
                + (f" ({esc(data.get('basis'))})" if data.get("basis") else "") + "</p>")
    for key in ("summary", "note", "category"):
        if data.get(key):
            head += f"<p class='ev-note'>{esc(key)}: {esc(data[key])}</p>"
    body = _obs_table(data["observations"]) if data.get("observations") and status != "failed" else ""
    return f"<div class='ev-sub'>{esc(dict(_SURFACE_FIELDS)[name])}{badge(status)}</div>{reason}{head}{body}"


def render_surface_section(gene: dict) -> str:
    """The four surface fields kept separate; cell-line context always labelled."""
    ev = gene.get("surface_evidence")
    if not ev:
        return ""
    fields = "".join(_surface_field(n, ev[n]) for n, _ in _SURFACE_FIELDS if ev.get(n))
    related = "".join(
        f"<p class='ev-note'>Related antigen: <b>{esc(r.get('antigen'))}</b> "
        f"({esc(r.get('relationship'))}) — {esc(r.get('note'))}</p>"
        for r in ev.get("related_antigens") or [])
    questions = "".join(f"<li>{esc(q)}</li>" for q in ev.get("open_questions") or [])
    return (f"<div class='section'><h3>Surface evidence</h3>"
            f"<p class='ev-note'>Report only — not used in the priority score. A status "
            f"badge says whether the source returned evidence, not whether the protein is "
            f"on the cell surface. &ldquo;no record&rdquo; never means &ldquo;not on the "
            f"surface&rdquo;.</p>{_interpretation(ev.get('interpretation') or {})}"
            f"{fields}{related}<div class='ev-sub'>Open questions</div><ul>{questions}</ul></div>")


def _annotated(value) -> str:
    """Wording for an annotation flag: False is an absent annotation, not a finding."""
    if value is None:
        return "not established (source returned no usable record)"
    return ("yes" if value else
            "not named in the retrieved record — an absent annotation, not evidence of "
            "absence")


def _detected(value) -> str:
    return "yes" if value else "not established (not detected in the CSPA samples, or no data)"


def _interpretation(i: dict) -> str:
    if not i:
        return ""
    rows = [["Plasma membrane named in the record", _annotated(i.get("plasma_membrane_annotated"))],
            ["Membrane named, compartment unspecified",
             _annotated(i.get("unspecified_membrane_annotated"))],
            ["Extracellular domain annotated", _annotated(i.get("extracellular_domain_annotated"))],
            ["Topology", esc(i.get("topology_class") or "not established")],
            ["Detected on the surface by mass spectrometry (CSPA)",
             _detected(i.get("surface_detected_by_mass_spec"))]]
    return "<div class='ev-sub'>What the evidence says</div>" + table(["", ""], rows)


def render_evidence_sections(gene: dict) -> str:
    """All report-only source sections for one gene panel."""
    modality = (gene.get("modality") or {}).get("modality_class")
    head = (f"<div class='section'><h3>Modality</h3><p>{esc(modality)} — from this gene's "
            "own OpenTargets tractability, not from any related antigen.</p></div>"
            if modality else "")
    return head + "".join([
        envelope_section("Genomic alterations — cBioPortal", gene.get("cbioportal"), _cbioportal),
        envelope_section("Gene essentiality — DepMap", gene.get("depmap"), _depmap),
        envelope_section("Compound activity — ChEMBL", gene.get("chembl"), _chembl),
        envelope_section("Clinical trials — ClinicalTrials.gov", gene.get("clinical_trials"),
                         _trials),
        render_surface_section(gene),
    ])


# ── run-level: cBioPortal co-alteration ───────────────────────────────────────

def _pair_rows(pairs: list[dict]) -> tuple[list[list], list[bool]]:
    rows, flags = [], []
    for p in pairs:
        t = p["table"]
        lo, hi = p["or_ci95_corrected"]
        rows.append([
            f"{esc(p['gene_a'])} · {esc(p['gene_b'])}", str(p["jointly_profiled"]),
            f"{t['both']}/{t['a_only']}/{t['b_only']}/{t['neither']}",
            fmt(p.get("fisher_p")) if p["eligible"] else "not tested",
            fmt(p.get("q_value_bh")) if p["eligible"] else "—",
            f"{fmt(p['odds_ratio_corrected'], 2)} [{fmt(lo, 2)}, {fmt(hi, 2)}]",
            esc(p.get("tendency", "")),
        ])
        flags.append(bool(p.get("significant_fdr")))
    return rows, flags


def render_coalteration_section(run_dir: Path) -> str | None:
    """The co-alteration tab, or None when this run has no cBioPortal analysis."""
    path = Path(run_dir) / "cbioportal_pairwise.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    cohort = data["cohort"]
    headers = ["Pair", "Jointly profiled", "Both / A only / B only / neither",
               "Fisher p (two-sided)", "BH q", "Odds ratio [95% CI]*", "Tendency"]
    rows, flags = _pair_rows(data["pairs"])
    primary = ("<div class='ev-sub'>Any alteration — patients profiled for every "
               "alteration type</div>" if data.get("by_alteration_type") else "")
    out = [
        f"<p>Study <code>{esc(cohort['study'])}</code> · {cohort['patients']} patients "
        f"({cohort['duplicate_samples_dropped']} duplicate samples dropped) · "
        f"{esc(cohort['cohort_policy'])}.</p>",
        f"<p class='ev-note'>Pairs need ≥ {cohort['min_jointly_profiled']} jointly profiled "
        f"patients to be tested; highlighted rows have BH q ≤ {cohort['fdr_threshold']}. "
        "*Odds ratio uses a +0.5 (Haldane–Anscombe) correction with a Woolf CI — a separate "
        "estimator from the Fisher p-value, which uses the raw counts. Report only — not "
        "used in the priority score.</p>",
        primary + table(headers, rows, flags),
    ]
    out += _by_type_tables(data, headers)
    sens = data.get("sensitivity_analysis")
    if sens:
        s_rows, s_flags = _pair_rows(sens["pairs"])
        out.append(f"<div class='ev-sub'>{esc(sens['label'])}</div>"
                   + table(headers, s_rows, s_flags))
        out += _by_type_tables(sens, headers)
    return "".join(out)


def _by_type_tables(block: dict, headers: list[str]) -> list[str]:
    """One table per alteration type, each on its own denominator."""
    out = []
    for t, sub in (block.get("by_alteration_type") or {}).items():
        rows, flags = _pair_rows(sub["pairs"])
        out.append(f"<div class='ev-sub'>{esc(_TYPE_LABELS.get(t, t))} only — patients "
                   "profiled for this type; separate FDR family</div>"
                   + table(headers, rows, flags))
    return out
