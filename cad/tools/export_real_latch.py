"""Export the working latch in its seated pose and verify each machining master."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"cad/src"))
from real import arm as A
from quote_hands import check_export

bd = A.bd


def export():
    directory = ROOT/"cad/STEP/real"
    revision = directory/"revision"
    revision.mkdir(exist_ok=True)
    parts = {"hand": A.hand(), "hook": A.hook(), "finger ratchet": A.finger_ratchet(), **A.finger_latch()}
    for name, shape in parts.items():
        shape.label = name
        filename = revision/(name.replace(" ", "_")+".step")
        bd.export_step(shape, filename)
        check_export(shape, filename)
    filename = directory/"finger_latch.step"
    assembly = bd.Compound(children=list(parts.values()))
    assembly.label = "finger latch L"
    bd.export_step(assembly,filename)
    imported = bd.import_step(filename)
    assert len(imported.solids()) == len(parts) and imported.is_valid


if __name__ == "__main__":
    export()
