"""Apply BH once per declared family after all decisions have finished."""
from collections import defaultdict


def adjust(cards):
    families = defaultdict(list)
    def all_cards(items):
        for card in items:
            yield card
            yield from all_cards(card.get("world_rules", []))
    for card in all_cards(cards):
        for test in list(card["tests"].values()) + card["activation"].get("tests", []):
            # Reach selection is prespecified across the full preview catalogue,
            # including menus the operator does not select for fitting.
            if test.get("family") == "selection_reached":
                continue
            if test.get("p") is not None:
                families[test["family"]].append(test)
    for group in families.values():
        ranked = sorted(group, key=lambda t:t["p"])
        q = 1.
        for i in range(len(ranked)-1, -1, -1):
            test = ranked[i]
            q = min(q, test["p"] * len(group)/(i+1))
            test.update(q=q, family_size=len(group))
