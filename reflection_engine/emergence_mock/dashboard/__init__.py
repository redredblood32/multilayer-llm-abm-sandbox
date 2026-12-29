"""Embeddable, read-only Reflection dashboard; importing never renders a page."""

def render_dashboard(measurement, *, agent_type_id=None, rules_preview=None, initial_view="Cohorts", rules_tab=None, rules_publication=None) -> None:
    """Render a path, engine dataset reference, or validated memory projection.

    Hosts that already own type selection pass agent_type_id. Scoped report
    measurements naturally expose their single recorded type. The mock host may supply illustrative cards
    separately from its selected measurement.
    """
    from .shell import render
    render(measurement, agent_type_id=agent_type_id, rules_preview=rules_preview, initial_view=initial_view, rules_tab=rules_tab, rules_publication=rules_publication)
