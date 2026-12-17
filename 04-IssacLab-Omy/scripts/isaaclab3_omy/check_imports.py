# cyclo_lab OMY 코드의 isaaclab import 가 Isaac Lab 3.0 에 존재하는지 정적 점검
import ast
import importlib
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
files = [p for d in ("manager_based/manipulation/reach", "manager_based/manipulation/lift") for p in (root / d).rglob("*.py")]
files = [p for p in files if "/omy" in str(p) or p.parent.name in ("reach", "lift", "mdp")]
files += [root / "assets/robots/OMY.py"]
missing, ok = {}, 0
for f in files:
    for node in ast.walk(ast.parse(f.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0].startswith("isaaclab"):
            try:
                mod = importlib.import_module(node.module)
            except Exception as e:  # noqa: BLE001
                missing.setdefault(f"{node.module} (module: {type(e).__name__})", set()).add(f.relative_to(root).as_posix())
                continue
            for a in node.names:
                if a.name != "*" and not hasattr(mod, a.name):
                    try:
                        importlib.import_module(f"{node.module}.{a.name}")
                        ok += 1
                    except Exception:  # noqa: BLE001
                        missing.setdefault(f"{node.module}.{a.name}", set()).add(f.relative_to(root).as_posix())
                else:
                    ok += 1
print(f"files={len(files)} resolved={ok} missing={len(missing)}")
for k, v in sorted(missing.items()):
    print(f"  MISSING {k}  <- {', '.join(sorted(v))}")
