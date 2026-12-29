import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from .loader import DataError

LEVELS = ("Topic", "Sub-topic", "Wording group", "Wording")


def ids(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return value or []


@dataclass
class Ladder:
    nodes: dict
    paths: dict
    simple: bool


def build(run, cohort):
    def table(name):
        return [r for r in run.tables[name] if r["agent_type_id"] == cohort]
    hierarchy = {r["node_id"]: r for r in table("hierarchy_node_table")}
    simple = not hierarchy or all(r["pyramid_level"] is None for r in hierarchy.values())
    words = {r["inventory_id"]: r["label"] for r in table("low_level_inventory_table")}
    counts = Counter((m["topic"], m["inventory"]) for m in run.mentions if m["type"] == cohort)
    mapped = defaultdict(list)
    for topic, word in counts:
        mapped[topic].append(word)
    nodes, paths = {}, {}
    word_counts = defaultdict(Counter)
    def node(key, parent, level, label):
        if key not in nodes:
            nodes[key] = dict(id=key, parent=parent, level=level, label=label, children=[], sublabel="")
            if parent:
                nodes[parent]["children"].append(key)
        elif nodes[key]["parent"] != parent:
            raise DataError(f"Conflicting topic parents for {key}")
    for cat in table("high_level_category_table"):
        top = cat["highlevel_id"]
        if top not in mapped:
            continue
        node(top, None, 0, cat["highlevel_label"])
        ancestor = {}
        if not simple:
            stack, visited = list(ids(cat["source_node_ids"])), set()
            while stack:
                key = stack.pop()
                if key in visited:
                    continue
                visited.add(key)
                r = hierarchy[key]
                stack.extend(ids(r["source_node_ids"]))
                level = {"llm": 1, "semantic_embedding": 2}.get(r["operation_kind"])
                if int(r["pyramid_level"]) == 1 and level:
                    for word in ids(r["inventory_ids"]):
                        if ancestor.setdefault((word, level), key) != key:
                            raise DataError(f"Ambiguous ancestor of {word} at level {level}")
        for word in mapped[top]:
            path = [top]
            if not simple:
                for level in (1, 2):
                    try:
                        key = ancestor[word, level]
                    except KeyError:
                        raise DataError(f"Missing level {level} ancestor for {word}") from None
                    node(key, path[-1], level, hierarchy[key]["label"])
                    path.append(key)
            # Older dictionaries may reuse a wording under more than one topic.
            leaf = f"{top}/{word}" if simple else word
            node(leaf, path[-1], 3, words[word])
            paths[top, word] = (*path, leaf)
            for key in path:
                word_counts[key][words[word]] += counts[top, word]
    if paths.keys() != counts.keys():
        raise DataError("Mapped mentions reference a missing category.")
    for key, counter in word_counts.items():
        nodes[key]["sublabel"] = " · ".join(w for w, _ in sorted(counter.items(), key=lambda x:(-x[1],x[0]))[:3])
    return Ladder(nodes, paths, simple)

