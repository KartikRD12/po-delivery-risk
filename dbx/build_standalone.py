"""Build sap_ecc_databricks_standalone.py = notebook + local/pipeline code in one file.

Run after changing either:  python dbx/build_standalone.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = ["config", "features", "train_po_model", "clear_to_build"]     # in import order

nb = (HERE / "sap_ecc_databricks.py").read_text()
start, end = nb.index("# <pipeline-code>"), nb.index("# </pipeline-code>")
parts = ["# The code of the model: nothing to fill in here, your settings are above. (Generated from local/pipeline: edit it there.)",
         "import types", "", "PIPELINE = {}"]
for name in MODULES:
    code = (HERE.parent / "local" / "pipeline" / f"{name}.py").read_text()
    assert "'''" not in code, name
    parts.append(f"PIPELINE[{name!r}] = r'''{code}'''\n")
parts.append("""for _name, _code in PIPELINE.items():
    _module = types.ModuleType(_name)
    _module.__file__ = f"/tmp/po_delivery_risk/pipeline/{_name}.py"
    sys.modules[_name] = _module
    exec(compile(_code, f"{_name}.py", "exec"), _module.__dict__)
""")
nb = nb[:start] + "\n".join(parts) + nb[end + len("# </pipeline-code>\n"):]
(HERE / "sap_ecc_databricks_standalone.py").write_text(nb)
print("wrote sap_ecc_databricks_standalone.py")
