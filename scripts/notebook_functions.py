"""Load selected notebook functions without executing data downloads or run cells."""
import ast
import json
from pathlib import Path


def load_functions(notebook, names, namespace):
    wanted = set(names)
    found = set()
    for index, cell in enumerate(json.loads(Path(notebook).read_text())["cells"]):
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name in wanted]
        found.update(node.name for node in nodes)
        if nodes:
            exec(compile(ast.Module(body=nodes, type_ignores=[]), f"{notebook}:cell{index}", "exec"), namespace)
    if found != wanted:
        raise ValueError(f"Notebook functions missing: {sorted(wanted - found)}")
    return namespace
