"""Start Reflection's source-bound declaration, observed distributions and confirmation."""
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from html import escape
import json

import streamlit as st

from reflection_engine.Reflection_engine_main.imported_dataset import open_dataset
from reflection_engine.rule_distillation_system.cohort_design import freeze
from reflection_engine.rule_distillation_system.cohorts import CONTROLS
from reflection_engine.rule_distillation_system.contracts import digest
from reflection_engine.rule_distillation_system.handoff.reader import handoff_payload
from reflection_engine.rule_distillation_system.settings import Study
from reflection_engine.rule_distillation_system import worlds as parallel

@st.cache_data(show_spinner=False, max_entries=2)
def _source_summary(source_identity, _source):
    if "upload" in _source:
        header = handoff_payload(json.loads(_source["upload"]))
        return header["run_id"], len(header["agents"])
    with open_dataset(_source["dataset_ref"], verify=False) as reader:
        return reader.ref.run_id, sum(row["agent_count"] for row in reader.ref.agent_types)


@st.cache_data(show_spinner=False, max_entries=2)
def _source_worlds(source_identity, _source):
    """Agent groups, stored person fingerprints and message senders for the world builder."""
    if "upload" in _source:
        return parallel.scan(json.loads(_source["upload"]))
    with open_dataset(_source["dataset_ref"], verify=False) as reader:
        return parallel.scan(reader)


def _label(group):
    c = group["criteria"]
    if "menus" in group:
        menus = [" / ".join(o["label"] for o in menu["distribution"]) for menu in group["menus"].values()]
        parts = [c["agent_type"], "DP " + ", ".join(map(str, group["decision_points"])),
                 ", ".join(group["tasks"]), " · ".join(menus)]
        if "routed_task_id" in c:
            parts.append(c["routed_task_id"][-8:])
        if "action_space_id" in c:
            parts.append(c["action_space_id"][-8:])
    else:
        parts = [c["agent_type"], f"DP {c['decision_point']}", str(group["task"] or group["item"]),
             c["routed_task_id"][-8:], c["action_space_id"][-8:]]
    if "abm_colour" in c:
        parts.append(c["abm_colour"])
    if "contacted_before_decision" in c:
        parts.append("Contacted" if c["contacted_before_decision"] else "No prior contact")
    return " · ".join(parts)


# Flat dark series colours; options past the sixth fall back to a grey ladder.
_SERIES = ("#8fb7ff", "#e2bd72", "#82d9bd", "#d4a5e6", "#ff9898", "#c8c8c8", "#8d8d8d", "#5e5e5e")
_FILTERS = {"all": "All", "eligible": "Eligible", "counts": "Too few per choice"}
# Display names for the stored fit.status values; the stored values themselves never change.
_STATUS_LABELS = {"eligible": "Eligible", "counts only": "Too few per choice", "unavailable": "Not fitted"}
_OVERVIEW_CSS = """<style>
.rc-overview{--rc-border:var(--flat-border,#242424);--rc-strong:var(--flat-border-strong,#343434);
  --rc-text:var(--flat-text,#f5f5f5);--rc-soft:var(--flat-soft,#c8c8c8);--rc-muted:var(--flat-muted,#8d8d8d);
  color:var(--rc-text);font-size:.82rem;font-variant-numeric:tabular-nums}
.rc-section{padding:.55rem 0 .65rem;border-top:1px solid var(--rc-border)}
.rc-section:first-child{border-top:0;padding-top:.1rem}
.rc-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:.25rem .9rem;margin:0 0 .4rem}
.rc-head strong{font-weight:650;color:var(--rc-text)}
.rc-legend{display:flex;flex-wrap:wrap;gap:.2rem .8rem;color:var(--rc-muted);font-size:.74rem}
.rc-key{display:inline-block;width:.55rem;height:.55rem;border-radius:1px;margin-right:.3rem;vertical-align:0}
.rc-row{display:grid;grid-template-columns:minmax(4.5rem,9rem) minmax(0,1fr) 2.6rem 6.4rem;gap:.7rem;
  align-items:center;margin:.2rem 0}
.rc-name{color:var(--rc-soft);overflow-wrap:anywhere}
.rc-bar{display:flex;gap:2px;height:.95rem;background:#080808;border:1px solid var(--rc-border);border-radius:2px;padding:1px}
.rc-bar span{height:100%;border-radius:1px}
.rc-bar.rc-dim span{opacity:.42}
.rc-empty{color:var(--rc-muted);font-size:.74rem;padding-left:.3rem}
.rc-n{color:var(--rc-soft);text-align:right}
.rc-status{border:1px solid var(--rc-strong);border-radius:2px;color:var(--rc-muted);font-size:.68rem;
  font-weight:650;padding:.12rem .4rem;text-align:center;white-space:nowrap}
.rc-status.rc-ok{color:#82d9bd;border-color:#2f5c4e}
.rc-table{width:100%;border-collapse:collapse}
.rc-table th,.rc-table td{border-bottom:1px solid var(--rc-border);padding:.42rem .55rem;text-align:left;
  font-weight:500;overflow-wrap:anywhere;vertical-align:middle}
.rc-table thead th{background:var(--flat-raised,#090909);color:var(--rc-muted);font-size:.72rem;font-weight:600}
.rc-table .rc-num{text-align:right}
.rc-counts{display:flex;flex-wrap:wrap;gap:.15rem .7rem;color:var(--rc-soft)}
.rc-worlds{margin:.1rem 0 .5rem .2rem;padding:.1rem 0 .1rem .7rem;border-left:1px solid var(--rc-strong)}
.rc-wsum{color:var(--rc-muted);font-size:.74rem;margin:0 0 .2rem}
.rc-wrow{display:grid;grid-template-columns:minmax(4.5rem,8.3rem) minmax(0,1fr) 10.5rem var(--rc-wcounts,10rem);gap:.7rem;
  align-items:center;margin:.12rem 0;font-size:.76rem}
.rc-wrow .rc-bar{height:.7rem}
.rc-wn{color:var(--rc-soft);text-align:right;white-space:nowrap}
.rc-wrow .rc-counts{font-size:.74rem;display:grid;grid-auto-flow:column;grid-auto-columns:3.3rem;justify-items:end;
  justify-content:end;font-variant-numeric:tabular-nums}
.rc-wn{font-variant-numeric:tabular-nums}
@media (max-width:640px){.rc-row{grid-template-columns:minmax(0,1fr) 2.4rem 6rem}
  .rc-row .rc-bar{grid-column:1/-1;grid-row:2}
  .rc-wrow{grid-template-columns:minmax(0,1fr) auto}.rc-wrow .rc-bar,.rc-wrow .rc-counts{grid-column:1/-1}
  .rc-wrow .rc-counts{justify-content:start}}
</style>"""


def _menu_rows(groups):
    """One row per menu card, grouped where decision points and exact options match."""
    sections = {}
    for group in groups.values():
        criteria = group["criteria"]
        name = [criteria["agent_type"]]
        if "abm_colour" in criteria:
            name.append(str(criteria["abm_colour"]))
        if "contacted_before_decision" in criteria:
            name.append("Contacted" if criteria["contacted_before_decision"] else "No prior contact")
        for cid, menu in group["menus"].items():
            options = tuple((o["key"], o["label"]) for o in menu["distribution"])
            section = sections.setdefault((tuple(group["decision_points"]), options),
                                          dict(decision_points=group["decision_points"], options=options,
                                               tasks=Counter(), rows=[]))
            section["tasks"].update(menu.get("tasks") or group["tasks"])
            section["rows"].append(dict(id=cid, name=" · ".join(name), menu=menu,
                                        eligible=menu["fit"]["status"] == "eligible"))
    ordered = sorted(sections.values(), key=lambda s: (s["decision_points"], [k for k, _ in s["options"]]))
    for section in ordered:
        section["task"] = section["tasks"].most_common(1)[0][0] if section["tasks"] else ""
        names = Counter(row["name"] for row in section["rows"])
        for row in section["rows"]:
            if names[row["name"]] > 1:  # same family split by routed task: tell rows apart
                row["name"] += " · " + row["id"][-6:]
        section["rows"].sort(key=lambda r: r["name"])
    return ordered


def _status(menu):
    fit = menu["fit"]
    reason = escape(fit["reason"] or "", quote=True)
    css = " rc-ok" if fit["status"] == "eligible" else ""
    label = _STATUS_LABELS.get(fit["status"], fit["status"].capitalize())
    return f"<span class='rc-status{css}' title='{reason}'>{escape(label)}</span>"


def _decision_label(section):
    points = section["decision_points"]
    head = ("DP " if len(points) == 1 else "DPs ") + ", ".join(map(str, points))
    return head + (" · " + section["task"] if section["task"] else "")


def _world_counts(menu):
    """Each world's choice counts and denominator; only for parallel-world previews."""
    worlds = (menu.get("worlds") or {}).get("worlds") or []
    return worlds if len(worlds) > 1 else []


def _worlds_html(menu):
    worlds = _world_counts(menu)
    if not worlds:
        return ""
    block = menu["worlds"]
    labels = {o["key"]: o["label"] for o in menu["distribution"]}
    keys = [o["key"] for o in menu["distribution"]]
    head = (f"{block['persons']} distinct citizens · {len(worlds)} worlds · {block['answers']} answers"
            + (f" · {block['in_all_worlds']} answered in every world" if block["in_all_worlds"] != block["persons"] else ""))
    selection = ("<span class='rc-status' title='Paired within-citizen reach differs across worlds after adjustment across all menu reach tests. Choice comparisons condition on reaching this decision.'>Reach differs across worlds</span>" if block.get("selected_by_treatment") else "")
    rows = []
    for w in worlds:
        n, roster = w["answered"], w["roster"]
        segments = "".join(
            f"<span style='flex:{w['option_counts'][k]} 1 0;background:{_SERIES[i % len(_SERIES)]}'></span>"
            for i, k in enumerate(keys) if w["option_counts"][k]) if n else "<span class='rc-empty'>No answers</span>"
        counts = "".join(f"<span title='{escape(labels[k], quote=True)}'><i class='rc-key' style='background:"
                         f"{_SERIES[i % len(_SERIES)]}'></i>{w['option_counts'][k]}/{n}</span>" for i, k in enumerate(keys))
        reached = (f"Reached by {w['reached']} of {roster} citizens in this world; {n} answered. Choice counts "
                   f"are out of the {n} who answered." if roster is not None
                   else f"Reached by {w['reached']}; {n} answered.")
        of = f"/{roster}" if roster is not None else ""
        summary = "; ".join(f"{labels[k]} {w['option_counts'][k]} of {n}" for k in keys)
        fit = next((v["fit"] for v in menu.get("world_fits", []) if v["world"] == w["world"]), None)
        if fit:
            reached += " " + _STATUS_LABELS[fit["status"]] + ". " + (fit["reason"] or "")
        rows.append(f"<div class='rc-wrow' title='{escape(reached, quote=True)}'><span class='rc-name'>{escape(w['world'])}</span>"
                    f"<div class='rc-bar' role='img' aria-label='{escape(summary, quote=True)}'>{segments}</div>"
                    f"<span class='rc-wn'>{w['reached']}{of} reached · {n} answered</span>"
                    f"<span class='rc-counts'>{counts}</span></div>")
    # One fixed column per option, so counts line up across the worlds of a decision.
    return (f"<div class='rc-worlds' style='--rc-wcounts:{3.3 * len(keys) + .7 * (len(keys) - 1):.1f}rem'>"
            f"<p class='rc-wsum'>{escape(head)}</p>{selection}{''.join(rows)}</div>")


def _chart_html(sections):
    parts = []
    for section in sections:
        legend = "".join(f"<span><i class='rc-key' style='background:{_SERIES[i % len(_SERIES)]}'></i>"
                         f"{escape(label)}</span>" for i, (_, label) in enumerate(section["options"]))
        parts.append(f"<div class='rc-section'><div class='rc-head'><strong>{escape(_decision_label(section))}"
                     f"</strong><span class='rc-legend'>{legend}</span></div>")
        for row in section["rows"]:
            menu, n = row["menu"], row["menu"]["answers"]
            summary = "; ".join(f"{o['label']} {o['count']}" for o in menu["distribution"])
            if n:
                segments = "".join(
                    f"<span style='flex:{o['count']} 1 0;background:{_SERIES[i % len(_SERIES)]}' "
                    f"title='{escape(o['label'], quote=True)}: {o['count']} ({o['count'] / n:.0%})'></span>"
                    for i, o in enumerate(menu["distribution"]) if o["count"])
            else:
                segments = "<span class='rc-empty'>No completed answers</span>"
            dim = "" if row["eligible"] else " rc-dim"
            parts.append(f"<div class='rc-row'><span class='rc-name'>{escape(row['name'])}</span>"
                         f"<div class='rc-bar{dim}' role='img' aria-label='{escape(summary, quote=True)}'>"
                         f"{segments}</div><span class='rc-n'>{n}</span>{_status(menu)}</div>")
            parts.append(_worlds_html(menu))
        parts.append("</div>")
    return "".join(parts)


def _table_html(sections):
    rows = [(s, r) for s in sections for r in s["rows"]]
    menus = [r["menu"] for _, r in rows]
    # Show supporting columns only when they add information beyond the answer count.
    show_persons = any(m["persons"] != m["answers"] for m in menus)
    show_missing = any(m["missing"] for m in menus)
    show_worlds = any(_world_counts(m) for m in menus)
    numeric = ["Answers"] + ["Persons"] * show_persons + ["Missing"] * show_missing
    head = "".join(f"<th scope='col'>{h}</th>" for h in ("Decision", "Cohort"))
    head += "".join(f"<th scope='col' class='rc-num'>{h}</th>" for h in numeric)
    head += "<th scope='col'>Choices</th>" + "<th scope='col'>By world</th>" * show_worlds + "<th scope='col'>Status</th>"
    body = []
    for section, row in rows:
        menu = row["menu"]
        counts = "".join(f"<span title='{escape(o['label'], quote=True)}'><i class='rc-key' "
                         f"style='background:{_SERIES[i % len(_SERIES)]}'></i>{o['count']}</span>"
                         for i, o in enumerate(menu["distribution"]))
        values = [menu["answers"]] + [menu["persons"]] * show_persons + [len(menu["missing"])] * show_missing
        body.append(f"<tr><td>{escape(_decision_label(section))}</td><td>{escape(row['name'])}</td>"
                    + "".join(f"<td class='rc-num'>{v}</td>" for v in values)
                    + f"<td><span class='rc-counts'>{counts}</span></td>"
                    + (f"<td>{_world_cell(menu)}</td>" if show_worlds else "") + f"<td>{_status(menu)}</td></tr>")
    return (f"<table class='rc-table'><thead><tr>{head}</tr></thead><tbody>"
            + "".join(body) + "</tbody></table>")


def _world_cell(menu):
    keys = [o["key"] for o in menu["distribution"]]
    lines = []
    for w in _world_counts(menu):
        counts = " · ".join(str(w["option_counts"][k]) for k in keys)
        lines.append(f"<span>{escape(w['world'])}: {counts} of {w['answered']}</span>")
    return "<span class='rc-counts'>" + "".join(lines) + "</span>"


def _menu_overview(catalog, key):
    """Chart or compact table of every menu card, filterable by fit status."""
    sections = _menu_rows(catalog["cohorts"])
    total = sum(len(s["rows"]) for s in sections)
    eligible = sum(r["eligible"] for s in sections for r in s["rows"])
    sizes = {"all": total, "eligible": eligible, "counts": total - eligible}
    with st.container(horizontal=True, key=key + "_overview_controls"):
        view = st.segmented_control("View", ["Chart", "Table"], default="Chart", key=key + "_view",
                                    label_visibility="collapsed") or "Chart"
        shown = st.segmented_control("Show", list(_FILTERS), default="all", key=key + "_filter",
                                     format_func=lambda f: f"{_FILTERS[f]} {sizes[f]}",
                                     label_visibility="collapsed") or "all"
    if shown != "all":
        sections = [dict(s, rows=[r for r in s["rows"] if r["eligible"] == (shown == "eligible")])
                    for s in sections]
        sections = [s for s in sections if s["rows"]]
    if not sections:
        st.caption("No menus match this filter.")
        return
    body = _chart_html(sections) if view == "Chart" else _table_html(sections)
    st.html(_OVERVIEW_CSS + f"<div class='rc-overview'>{body}</div>")


def show_distribution(catalog, key=None):
    """Show the summary on Start Reflection and the inspector in the saved Dashboard."""
    summary, groups = catalog["summary"], catalog["cohorts"]
    if catalog["schema"] == "rule_cohort_preview.v2":
        if key is not None:
            st.caption(f"{summary['answers']:,} completed answers · {summary['persons']:,} distinct persons · "
                       f"{summary['cohorts']} cohorts · {summary['eligible_menus']} of {summary['menus']} menus eligible to fit")
        if catalog["coverage"]:
            with st.expander(f"Excluded observations ({len(catalog['coverage'])})"):
                st.dataframe(catalog["coverage"], hide_index=True)
        if not groups:
            st.info("No observations match these grouping controls.")
            return
        _menu_overview(catalog, key or "rule_preview_" + catalog["source_sha256"][:12])
        if key is None:
            return
        pid = st.selectbox("Inspect a cohort", groups.keys(), format_func=lambda k: _label(groups[k]), key=key)
        for cid, menu in groups[pid]["menus"].items():
            st.markdown("**" + " / ".join(o["label"] for o in menu["distribution"]) + "**")
            st.caption(f"{menu['answers']} answers · {menu['persons']} persons · {menu['fit']['status']}"
                       + (f" · {menu['fit']['reason']}" if menu["fit"]["reason"] else ""))
            st.dataframe(menu["distribution"], hide_index=True,
                         column_config={"share": st.column_config.NumberColumn("Share", format="percent")})
            with st.expander("Membership and arm breakdown", key=key+"_details_"+cid):
                st.json(dict(parent_cohort_id=pid, menu_card_id=cid, completed=menu["completed_ids"],
                             missing=menu["missing"], provenance=menu["observation_context"],
                             arms=menu["arms"], copies=menu["copies"], fit=menu["fit"]))
        return
    if key is not None:
        st.caption(f"{summary['answers']:,} completed answers · {summary['persons']:,} distinct persons · "
                   f"{summary['cohorts']} cohorts · {summary['pass_gate']} pass the variation gate")
    if catalog["coverage"]:
        with st.expander(f"Excluded observations ({len(catalog['coverage'])})"):
            st.dataframe(catalog["coverage"], hide_index=True)
    if not groups:
        st.info("No comparable cohorts were found with these settings.")
        return
    bars, rows = [], []
    for cid, g in groups.items():
        label = _label(g)
        for opt in g["distribution"]:
            bars.append(dict(Cohort=label, Option=opt["key"], Label=opt["label"], Count=opt["count"],
                             Share=opt["share"]))
        rows.append({"Cohort": label, "Answers": g["answers"], "Persons": g["persons"],
                     "Choices": ", ".join(f"{v['key']} ({v['label']}) {v['count']} · "
                                          + (f"{v['share']:.1%}" if v["share"] is not None else "—")
                                          for v in g["distribution"]),
                     "Missing": len(g["missing"]), "Gate": "Pass" if g["gate_passed"] else "Fail",
                     "Missing person ID": g["fit"]["missing_person"], "Missing arm": g["fit"]["missing_assignment"],
                     "Training": g["fit"]["status"].capitalize(), "Reason": g["fit"]["reason"]})
    st.dataframe(rows, hide_index=True)
    if key is None:
        return
    st.vega_lite_chart(bars, {"mark": "bar", "encoding": {
        "y": {"field": "Cohort", "type": "nominal", "title": None},
        "x": {"aggregate": "sum", "field": "Count", "type": "quantitative", "stack": "normalize",
              "axis": {"format": "%"}, "title": "Share of completed answers"},
        "color": {"field": "Option", "type": "nominal"},
        "tooltip": [{"field": field} for field in ("Cohort", "Option", "Label", "Count")]
    }}, use_container_width=True)
    cid = st.selectbox("Inspect a cohort", groups.keys(), format_func=lambda k: _label(groups[k]), key=key)
    g = groups[cid]
    st.caption(f"{g['answers']} answers from {g['persons']} persons. The gate requires at least "
               f"{g['gate_threshold']} answers for each of two choices.")
    st.dataframe(g["distribution"], hide_index=True)
    st.json(dict(cohort_id=cid, criteria=g["criteria"], arms=g["arms"], copies=g["copies"], fit=g["fit"],
                 missing_by_reason=dict(Counter(r["status"] for r in g["missing"]))), expanded=False)
    with st.expander("Observation membership"):
        st.json(dict(cohort_id=cid, completed=g["completed_ids"], missing=g["missing"]), expanded=False)


_DESIGNS = {"separate": "Analyse groups separately", "worlds": "Same citizens across parallel worlds"}
_DESIGN_HELP = ("Analyse groups separately: each source group is its own population, as in earlier runs.\n\n"
                "Same citizens across parallel worlds: the selected groups hold the same citizens (matched by "
                "their stored profile fingerprint) under different conditions. Each comparable decision is "
                "shown once; the worker tests whether choices differ across worlds by shuffling world labels "
                "within each citizen, and trains individual rules across worlds with every copy of a citizen "
                "in the same validation fold. Messages from senders that are not agents in the source (for "
                "example a scenario broadcast) are always counted apart from messages between citizens, so a "
                "world-specific broadcast stays distinguishable.")


def _copy_base(agent_type):
    return agent_type.split("__copy__", 1)[0]


def _default_world_name(agent_type):
    """“Copy 5” for `Citizen__copy__5`; other groups keep their source name."""
    base, sep, number = agent_type.partition("__copy__")
    return f"Copy {number}" if sep and number else agent_type


def _ui_defaults(design, scan):
    """Builder state that reproduces a saved study; heuristics when nothing was saved."""
    groups = [g["agent_type"] for g in scan["groups"]]
    study = ((design or {}).get("preview") or {}).get("study") or {}
    if study.get("layout") == "within_person" and study.get("assignments"):
        arm_of = {}
        for a in study["assignments"]:
            arm_of.setdefault(a["agent_id"], a["arm"])
        names = {}
        for agent in scan["agents"]:
            if agent["agent_id"] in arm_of:
                names.setdefault(agent["agent_type"], arm_of[agent["agent_id"]])
        grouped = set(study.get("type_groups") or {}) | set((study.get("type_groups") or {}).values())
        control = next(iter((study.get("type_groups") or {}).values()), groups[0] if groups else None)
        return dict(mode="worlds", control=control,
                    worlds={t: dict(include=t in grouped, name=names.get(t, _default_world_name(t))) for t in groups})
    bases = Counter(_copy_base(t) for t in groups)
    control = next((t for t in groups if "__copy__" not in t and bases[t] > 1), groups[0] if groups else None)
    persons = {a["person"] for a in scan["agents"] if a["agent_type"] == control and a["person"]}
    shared = {t for t in groups if persons & {a["person"] for a in scan["agents"] if a["agent_type"] == t}}
    return dict(mode="separate", control=control,
                worlds={t: dict(include=t in shared, name=_default_world_name(t)) for t in groups})


def _matching_html(checks):
    """One line on how citizens match across the selected worlds, then any identity problems."""
    n = len(checks["worlds"])
    parts = [f"<strong>{checks['matched_all']} citizens in all {n} worlds</strong>"]
    if checks["persons"] != checks["matched_all"]:
        parts.append(f"{checks['persons']} distinct citizens")
    flags = []
    for item in checks["partial"][:6]:
        flags.append(f"Citizen {escape(str(item['person'])[:10])} is only in " + escape(", ".join(item["worlds"])))
    if len(checks["partial"]) > 6:
        flags.append(f"{len(checks['partial']) - 6} more citizens are missing from some worlds")
    for item in checks["duplicates"]:
        flags.append(f"Two agents of {escape(item['world'])} share citizen {escape(str(item['person'])[:10])}: "
                     + escape(", ".join(map(str, item["agents"]))))
    if checks["missing_person"]:
        flags.append(f"{len(checks['missing_person'])} agents have no stored profile fingerprint")
    for item in checks["person_conflicts"][:6]:
        flags.append(f"Agent {escape(str(item['agent_id']))} has task-level fingerprints that differ from its agent record")
    body = "<span>" + " · ".join(parts) + "</span>"
    if flags:
        body += "<ul>" + "".join(f"<li>{f}</li>" for f in flags) + "</ul>"
    return f"<div class='rule-worlds-match{' rule-worlds-flag' if flags else ''}'>{body}</div>"


def _kept(wkey, default, shadow, shown_before, shown):
    """Seed a builder widget from the value it last had. Streamlit drops a widget's state while it is
    not drawn (separate analysis, or the row that became the control), so the builder keeps its own copy."""
    session = st.session_state
    if wkey not in session or wkey not in shown_before:
        session[wkey] = shadow.get(wkey, default)
    shown.add(wkey)
    return wkey


def _study_design(scan, defaults, key):
    """Study design control. Returns the study declaration ({} keeps the earlier separate analysis) and
    the reason a preview is not possible, if any."""
    session = st.session_state
    shadow = session.setdefault(key + "_worlds_ui", {})
    shown_before = session.get(key + "_worlds_shown", set())
    shown = set()
    session[key + "_worlds_shown"] = shown
    with st.container(key="rule_study_heading"):
        st.markdown("#### Study design", help=_DESIGN_HELP)
    mode = st.segmented_control("Study design", list(_DESIGNS), format_func=_DESIGNS.get, default=defaults["mode"],
                                key=key + "_design", label_visibility="collapsed", required=True,
                                persist_state="page") or defaults["mode"]
    if mode != "worlds":
        return {}, None
    groups = scan["groups"]
    types = [g["agent_type"] for g in groups]
    if len(types) < 2:
        return {}, "Parallel worlds need at least two source groups"

    def kept(wkey, default):
        return _kept(wkey, default, shadow, shown_before, shown)

    with st.container(key="rule_worlds"):
        ckey = key + "_world_control"
        if shadow.get(ckey) not in types:
            shadow.pop(ckey, None)
        kept(ckey, defaults["control"] if defaults["control"] in types else types[0])
        control = st.selectbox("Control world", types, key=ckey,
                               help="The world the others are compared with. Its group name becomes the "
                                    "shared name of the merged decisions.")
        shadow[ckey] = control
        names, chosen = {}, {}
        for i, group in enumerate(groups):
            t = group["agent_type"]
            saved = defaults["worlds"].get(t, dict(include=False, name=_default_world_name(t)))
            with st.container(horizontal=True, key=f"rule_world_row_{i}", vertical_alignment="center"):
                # The control row is a separate, fixed widget so a group's own choice survives a control change.
                if t == control:
                    st.checkbox(f"{t} · {group['agents']} agents", value=True, key=f"{key}_world_in_{t}_control",
                                disabled=True, help="The control is always one of the worlds.")
                    included = True
                else:
                    ikey = kept(f"{key}_world_in_{t}", saved["include"])
                    included = st.checkbox(f"{t} · {group['agents']} agents", key=ikey,
                                           help="Include this group as a parallel world of the same citizens.")
                    shadow[ikey] = included
                nkey = kept(f"{key}_world_name_{t}", saved["name"])
                name = st.text_input("World name", key=nkey, label_visibility="collapsed",
                                     disabled=not included, placeholder=_default_world_name(t))
                shadow[nkey] = name
            names[t] = name
            if included:
                chosen[t] = name
        # Fixed rule, not a choice: non-agent senders are always their own message kind.
        external = sorted(scan["external_senders"])
        try:
            study = parallel.build_study(scan["agents"], control, chosen, external_senders=external)
        except ValueError as exc:
            return None, str(exc)
        arms = {t: chosen[t].strip() for t in chosen}
        roster = [dict(a, arm=arms.get(a["agent_type"]), task_persons=set(a["task_persons"])) for a in scan["agents"]]
        checks = parallel.matching(roster, list(dict.fromkeys(arms[t] for t in [control] + list(chosen))))
        st.html(_matching_html(checks))
    return study, None


def _saved_at(stamp):
    try:
        return datetime.fromisoformat(stamp).astimezone().strftime("%d %b %Y, %H:%M").lstrip("0")
    except (TypeError, ValueError):
        return str(stamp)


def _confirmed_html(design):
    """Compact record of the saved design: badge, cohort count, local save time and short hash."""
    n = len(design["selected"])
    tip = ("Selection followed review of observed choices, so inference is exploratory. Design "
           + design["design_sha256"])
    return (f"<div class='rule-confirmed' title='{escape(tip, quote=True)}'><span class='rule-badge'>Saved</span>"
            f"<span>{n} cohort{'s' if n != 1 else ''} · {escape(_saved_at(design['frozen_at']))} · "
            f"<code>{escape(design['design_sha256'][:8])}</code></span></div>")


def _settings(defaults, key):
    st.markdown("#### Group observations by")
    # Drafts saved before the five checkboxes stored colour and contact separately.
    controls = dict(CONTROLS, abm_colour=defaults.get("colour") == "Split cohorts by colour",
                    contacted_before_decision=defaults.get("contact", False))
    controls.update(defaults.get("controls", {}))
    for fields in [(("decision_point", "Decision point"), ("routed_task_id", "Routed task"),
                    ("action_space_id", "Offered choices")),
                   (("abm_colour", "ABM colour"), ("contacted_before_decision", "Contact before the decision"))]:
        columns = st.columns(3)
        for column, (field, label) in zip(columns, fields):
            controls[field] = column.checkbox(label, controls[field], key=key+"_group_"+field)
    return controls


def _same_study(saved, current):
    """Whether the saved preview's study is the one the builder now declares.

    Separate analysis matches every saved arm-free study, including older ones whose families were
    declared by hand; reopening then previews with the saved study exactly as it was."""
    if current is None:
        return False
    if not current:
        return (saved or {}).get("layout", "none") == "none"
    try:
        return digest(asdict(Study.read(saved))) == digest(asdict(Study.read(current)))
    except (TypeError, ValueError):
        return False


def render_setup(api, source, source_hash, filename):
    identity = digest([source_hash, filename, source.get("dataset_ref")])
    session = st.session_state
    if session.get("_rule_setup_source") != identity:
        session["_rule_setup_source"] = identity
        session["_rule_setup_work"] = {}
    work = session["_rule_setup_work"]
    key = "rule_setup_" + identity
    defaults = api.store.read_cohort_draft(identity)
    try:
        run, agent_count = _source_summary(identity, source)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        st.error(f"Cannot read the roster for this source. {exc}")
        return None
    st.html(f"<div class='rule-source'><strong>{escape(filename)}</strong>"
            f"<span>{escape(run)} · {agent_count:,} agents</span></div>")
    try:
        scan = _source_worlds(identity, source)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        st.error(f"Cannot read the agent groups for this source. {exc}")
        scan = dict(groups=[], agents=[], external_senders={})
    study, blocked = _study_design(scan, _ui_defaults(defaults.get("design"), scan), key)
    controls = _settings(defaults, key)
    # The study is part of the draft: changing the design, a world, its name or the control clears the preview.
    draft = {"controls": controls, "study": study}
    revision = digest(draft)
    if work.get("revision") != revision:
        work.clear()
        work["revision"] = revision
    saved_design = defaults.get("design")
    if saved_design and (saved_design["preview"]["controls"] != controls
                         or not _same_study(saved_design["preview"]["study"], study)):
        saved_design = None
    with st.container(horizontal=True, key="rule_setup_actions"):
        preview_clicked = st.button("Preview cohorts", key=key+"_preview", type="primary",
                                    disabled=blocked is not None, help=blocked)
        restoring = (saved_design and "catalog" not in work and
                     st.button("Reopen saved cohort design", key=key+"_restore"))
    if preview_clicked or restoring:
        work.pop("design", None)
        work.pop("catalog", None)
        try:
            saved = saved_design["preview"] if restoring else {"study": study}
            with st.spinner("Preparing observed choice distributions…"):
                work["catalog"] = api.preview_rules(**source, study=saved.get("study") or {}, controls=controls,
                    repeat_evidence=saved.get("repeat_evidence", []),
                    version=1 if restoring and saved_design["schema"] == "rule_cohort_design.v1" else 2)
            if restoring:
                if digest(work["catalog"]) != digest(saved_design["preview"]):
                    raise ValueError("The saved catalogue differs from the current source. Preview the cohorts again.")
                work["design"] = saved_design
        except (ValueError, TypeError, KeyError, OSError) as exc:
            work.pop("catalog", None)
            st.error(f"Cannot preview these cohorts. {exc}")
    catalog = work.get("catalog")
    if catalog is None:
        return None
    show_distribution(catalog)
    # Preserve an explicitly reopened historical subset. A fresh preview includes all cohorts.
    selected = work["design"]["selected"] if work.get("design") else list(catalog["cohorts"])
    if st.button("Save cohort design", disabled=not selected, key=key+"_save"):
        try:
            design = freeze(catalog, selected)
        except ValueError as exc:
            st.error(str(exc))
        else:
            api.store.save_cohort_draft(identity, dict(draft, selected=selected, revision=revision, design=design))
            work["design"] = design
    if design := work.get("design"):
        st.html(_confirmed_html(design))
    return work.get("design")
