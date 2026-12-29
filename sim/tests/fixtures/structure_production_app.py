"""The production interface, split at its bootstrap for queued production calls.

Every function, constant and import is the real ``interface_v0.0004_1.py``
code. Queued calls run between the definitions and the bootstrap, the
point where Streamlit runs widget callbacks, and the rest of the page then
renders as usual.
"""
import ast
from pathlib import Path

from tests.fixtures import structure_production_driver as driver

SOURCE = Path(__file__).resolve().parents[2] / "simulation_engine" / "interface_designs" / "interface_v0.0004_1.py"
_tree = ast.parse(SOURCE.read_text(encoding="utf-8"), str(SOURCE))
_split = next(
    index for index, node in enumerate(_tree.body)
    if isinstance(node, ast.Expr) and ast.unparse(node) == "dashboard_preview.resolve_layout()"
)
namespace = {"__name__": "__main__", "__file__": str(SOURCE)}
exec(compile(ast.Module(body=_tree.body[:_split], type_ignores=[]), str(SOURCE), "exec"), namespace)
driver.before_render(namespace)
exec(compile(ast.Module(body=_tree.body[_split:], type_ignores=[]), str(SOURCE), "exec"), namespace)
