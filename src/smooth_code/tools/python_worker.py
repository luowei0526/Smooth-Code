"""Isolated worker for PythonNavigation. Its cwd is the validated source snapshot."""

import json
import sys
from pathlib import Path

import jedi


def analyze(request: dict) -> dict:
    root = Path.cwd()
    path = root / request["path"]
    project = jedi.Project(str(root), sys_path=[str(root), str(root / "src")], smart_sys_path=False,
                           load_unsafe_extensions=False)
    script = jedi.Script(path=path, project=project)
    if request["operation"] == "diagnostics":
        return {"diagnostics": [
            {"path": request["path"], "line": item.line, "column": item.column + 1,
             "end_line": item.until_line, "end_column": item.until_column + 1, "message": item.get_message()}
            for item in script.get_syntax_errors()[:100]
        ]}
    operation = request["operation"]
    line, column = request["line"], request["column"] - 1
    try:
        names = (script.goto(line, column, follow_imports=True) if operation == "definition"
                 else script.get_references(line, column, include_builtins=False))
    except ValueError:
        return {"error": "invalid_position"}
    locations = set()
    for name in names:
        if name.module_path is None or name.line is None or name.column is None:
            continue
        if operation == "references" and name.is_definition():
            continue
        target = name.module_path.resolve()
        if target.is_relative_to(root):
            locations.add((target.relative_to(root).as_posix(), name.line, name.column + 1, name.name))
    return {"locations": [{"path": path, "line": line, "column": column, "name": name}
                          for path, line, column, name in sorted(locations)[:100]],
            "truncated": len(locations) > 100}


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(sys.argv[1]))))
