"""Dashboard composition and shared filters for a selected saved measurement."""
from .state import key as state_key, reset_owned
from collections import Counter
import inspect
from html import escape

import streamlit as st

from . import data, theme
from .emergence import loader
from .emergence.identity import agent_token, picker_labels
from .emergence.origin import NAMES, RULES
from .selection import shared
from .views import cohorts, label_correlations, rules as rules_view


def _view_containers(tabs):
    """Use tracked tabs where available, with an active-view control on older hosts."""
    widget_key = state_key('dashboard_view')
    if 'on_change' in inspect.signature(st.tabs).parameters:
        return dict(zip(tabs, st.tabs(tabs, key=widget_key, on_change='rerun')))
    selected = st.radio('View', tabs, horizontal=True, key=widget_key)

    class View:
        def __init__(self, name):
            self.open = name == selected
            self.container = st.container()
        def __enter__(self):
            return self.container.__enter__()
        def __exit__(self, *args):
            return self.container.__exit__(*args)

    return {name: View(name) for name in tabs}


def _choose_type():
    state = st.session_state
    selected = state.get(state_key("agent_type"))
    if selected is None:
        state[state_key("agent_type")] = state[state_key("active_type")]
        return
    # Keep the active tab, but no old population, graph event, or pending job.
    keep = {state_key(k) for k in ("dashboard_view", "dashboard_run", "agent_type")}
    for key in list(state):
        if key.startswith(state_key("")) and key not in keep:
            del state[key]
    state[state_key("active_type")] = selected


def type_picker(types, identity, digest, initial=None):
    state = st.session_state
    if state.get(state_key("dashboard_run")) != identity:
        reset_owned(state)
        state[state_key("dashboard_run")] = identity
    if not types:
        st.info("This measurement has no recorded agent types.")
        return None
    shared_type = state.get("reflection_agent_type_selection")
    if digest and isinstance(shared_type, (tuple, list)) and len(shared_type) == 2 and shared_type[0] == digest:
        initial = shared_type[1]
    active = state_key("active_type")
    if state.get(active) not in types or state_key("agent_type") not in state:
        state[active] = initial if initial in types else next(iter(types))
    if len(types) == 1:
        st.html(f'<p class="ep-single-type">Agent type · {escape(types[state[active]])}</p>')
    else:
        state.setdefault(state_key("agent_type"), state[active])
        st.pills("Agent type", list(types), format_func=types.get,
                 key=state_key("agent_type"), on_change=_choose_type)
    if digest:
        state["reflection_agent_type_selection"] = (digest, state[active])
    return state[active]


def filter_options(run, cohort):
    population = [o for o in run.observations.values() if o["type"] == cohort]
    names = picker_labels(o['agent'] for o in population)
    dimensions = {}
    for field in ("phase", "task", "contacted", "agent_token"):
        values = {agent_token(o) if field == "agent_token" else o[field] for o in population}
        values.difference_update((None, "", "unspecified", "Unspecified"))
        if len(values) > 1:
            dimensions[field] = {v: names[v] if field == "agent_token" else str(v)
                                 for v in sorted(values, key=str)}
    sources = Counter(r["source"] for r in run.mentions if r["type"] == cohort and r["source"])
    return dimensions, dict(sorted(sources.items()))


def filters_panel(dimensions, sources, filters, rules, apply, *, prefix="", load_options=None):
    labels = dict(phase="Phase", task="Task", contacted="Contacted before deciding", agent_token="Agents")
    slots = st.columns(2) if dimensions and sources else [st.container()]
    def clear(defaults):
        st.session_state.update(defaults)
    if dimensions:
        keys = {field:state_key(prefix+"pop_"+field) for field in dimensions}
        count = sum(map(len, filters.values()))
        lazy = dict(on_change="rerun") if load_options else {}
        panel = slots[0].expander(f"Population filters ({count})", key=state_key(prefix+"options"), **lazy)
        if load_options and panel.open:
            load_options()
        if not load_options or panel.open:
            with panel, st.form(state_key(prefix+"population"), border=False):
                draft = {}
                for field, values in dimensions.items():
                    st.session_state.setdefault(keys[field], filters.get(field, []))
                    selected = st.multiselect(labels[field], list(values), format_func=values.get, key=keys[field])
                    if selected:
                        draft[field] = selected
                use, reset = st.columns(2)
                if use.form_submit_button("Apply"):
                    apply(draft, rules)
                if reset.form_submit_button("Clear", on_click=clear, args=({k: [] for k in keys.values()},)):
                    apply({}, rules)
    if sources:
        generation = state_key(prefix+"origin_reset")
        def reset_origins():
            st.session_state[generation] = st.session_state.get(generation,0)+1
        epoch = str(st.session_state.get(generation,0))
        keys = {source:state_key(prefix+"rule_"+epoch+"_"+source) for source in sources}
        noun = "override" if len(rules)==1 else "overrides"
        panel = slots[-1].expander(f"Advanced settings ({len(rules)} {noun})",
                                    key=state_key(prefix+"advanced"), on_change="rerun")
        if panel.open:
            with panel:
                st.markdown("**Origin rules**")
                with st.form(state_key(prefix+"origins"), border=False):
                    overrides = {}
                    for source, n in sources.items():
                        default = RULES.get(source, "unknown")
                        choices = ({"sender": "By sender identity"} if default == "sender" else {}) | NAMES
                        options = list(choices)
                        chosen = st.selectbox(f"{source} · {n:,}", options, format_func=choices.get,
                                              index=options.index(rules.get(source,default)), key=keys[source])
                        if chosen != default:
                            overrides[source] = chosen
                    use, reset = st.columns(2)
                    if use.form_submit_button("Apply rules"):
                        apply(filters, overrides)
                    if reset.form_submit_button("Reset to defaults", on_click=reset_origins):
                        apply(filters, {})
    caption = st.empty()
    if filters or rules:
        parts = [labels[k] + " · " + ", ".join(dimensions[k].get(v, str(v)) for v in vs[:3])
                 + (f" +{len(vs)-3}" if len(vs)>3 else "") for k,vs in filters.items() if vs and k in dimensions]
        if rules:
            parts.extend(f"{s} → {NAMES.get(v,v)}" for s,v in rules.items())
        caption.caption("Applied · " + "  |  ".join(parts))


def render(path, *, agent_type_id=None, rules_preview=None, initial_view="Cohorts", rules_tab=None, rules_publication=None) -> None:
    theme.apply_theme()
    try:
        _render(path, agent_type_id=agent_type_id, rules_preview=rules_preview, initial_view=initial_view, rules_tab=rules_tab, rules_publication=rules_publication)
    except (loader.DataError, OSError) as exc:
        st.error(f"Unable to display this measurement. {exc}")


def _render(path, *, agent_type_id=None, rules_preview=None, initial_view="Cohorts", rules_tab=None, rules_publication=None):
    menu = loader.dataset_menu(path)
    signature = menu[0] if menu else data.source_signature(path)
    if st.session_state.get(state_key("dashboard_run")) != signature:
        reset_owned(st.session_state)
        st.session_state[state_key("dashboard_run")] = signature
    types = menu[1] if menu else data.read(signature).types
    heading = st.empty()
    digest = path.get("measurement_sha256") if hasattr(path, "get") else None
    cohort = type_picker(types, signature, digest, agent_type_id)
    if cohort is None:
        return
    if menu and len(types) > 1:
        signature += ("agent-type", cohort)
    run = data.read(signature)
    inputs = data.inputs_for(signature)
    caps = data.availability(run, inputs, cohort)
    tabs = ["Cohorts"]
    result = rules_preview if rules_publication else data.rules_for(signature) or rules_preview
    caps["rules"] = result is not None
    if caps["rules"] or rules_tab:
        tabs.append(rules_tab or "Rules")
    if caps["correlations"]:
        tabs.append("Label correlations")
    if st.session_state.get(state_key("dashboard_view")) not in tabs:
        st.session_state[state_key("dashboard_view")] = initial_view if initial_view in tabs else tabs[0]
    containers = _view_containers(tabs)
    rules_panel = containers.get(rules_tab or "Rules")
    heading.html(f'<div class="ep-head"><h1>Reflection Dashboard</h1><p>Run · {escape(run.id)}</p></div>')
    if rules_panel is not None and rules_panel.open:
        # Streamlit cleans up hidden widget keys. Keep the reader's scope and
        # decision so returning to Cohorts restores its evidence threads.
        for key in list(st.session_state):
            if key.startswith((state_key("pop_"), state_key("rule_"))) or (
                key.startswith(state_key("builder_")) and key.endswith(("_decision", "_outcome"))
            ):
                st.session_state[key] = st.session_state[key]
        with rules_panel:
            if result is None:
                st.info("This measurement has no saved decision rule analysis.")
            else:
                rules_view.render(result, cohort, run.types[cohort], publication=rules_publication)
        return
    for projection, reason in caps.get("projection_errors", {}).items():
        if containers["Cohorts"].open or projection in ("hierarchy", "labels"):
            st.warning(f"{projection.capitalize()} unavailable · {reason}")
    dimensions, sources = filter_options(run, cohort)
    applied = state_key("applied")
    filters, rules = st.session_state.get(applied, ({}, {}))
    def apply(new_filters, new_rules):
        st.session_state[applied] = (new_filters, new_rules)
        st.rerun()
    filters_panel(dimensions, sources, filters, rules, apply)
    scope = data.scoped(signature, cohort, filters, rules)
    if not scope.obs:
        st.info("Nothing matches these filters.")
        return
    if containers["Cohorts"].open:
        with containers["Cohorts"]:
            cohorts.cohort_tab(signature, cohort, scope, rules)
        return
    if "Label correlations" in containers and containers["Label correlations"].open:
        display = {"time_mode": "cumulative"}
        timeline = data.timeline_for(signature, cohort, filters, rules, display)
        key, step, parent = shared({}, timeline, scope, st.session_state.get(state_key("label_correlations")))
        with containers["Label correlations"]:
            label_correlations.render(run, scope, data.ladder_for(signature, cohort), timeline,
                                      key, step, parent, display, cohort)
