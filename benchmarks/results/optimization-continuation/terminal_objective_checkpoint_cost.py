"""Compare direct and segmented scalar-objective work at fixed slot budgets."""

from pathlib import Path
import hashlib
import json
import time
from benchmarks.ad_demos.baseline import configure

configure("cpu")
from veros.checkpointing import BinomialSchedule, validate_schedule

root = Path(__file__).resolve().parent
parent = root / "public-tke-terminal-objective/result.json"
previous = json.loads(parent.read_text())
assert previous["status"] == "passed"
output = root / "terminal-objective-checkpoint-cost.json"
assert not output.exists()
started = time.perf_counter()
rows = []
for slots in (4, 8, 16, 32, 64, 84, 96):
    direct = validate_schedule(BinomialSchedule(3600, ram_checkpoints=slots))
    segment = validate_schedule(BinomialSchedule(1200, ram_checkpoints=slots))
    direct_work = 3600 + direct["recomputed_steps"]
    segmented_work = 3 * 3600 + 3 * segment["recomputed_steps"]
    rows.append(
        dict(
            ram_slots=slots,
            disk_slots=0,
            direct_forward_and_recomputed_steps=direct_work,
            generic_scalar_forward_and_recomputed_steps=segmented_work,
            known_observation_seed_forward_and_recomputed_steps=2 * 3600 + 3 * segment["recomputed_steps"],
            selected="direct" if direct_work <= segmented_work else "segmented",
            reverse_steps=3600,
            raw_checkpoint_capacity_bytes=slots * previous["checkpoint_statistics"]["state_bytes"],
        )
    )
report = dict(
    status="measured",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    source_sha256={
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in (
            "veros/checkpointing.py",
            "benchmarks/ad_demos/responses.py",
            "benchmarks/ad_demos/finite_response.py",
        )
    },
    rows=rows,
    ocean_steps=0,
    seconds=time.perf_counter() - started,
    scope="Validated action counts for a 3600-step affine terminal objective at fixed RAM-slot budgets. "
    "The generic scalar path runs values(), the VJP's canonical traversal, and checkpoint segment "
    "forwards. A known observation seed avoids values(). Reverse step counts are equal; modeled work "
    "compares forward and recomputed steps without treating them as measured wall time. Boundary "
    "carries, executable memory and disk I/O are outside raw checkpoint payloads. Four slots favor "
    "the segmented path; the verified 84-slot configuration favors the direct path.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], selected=[(row["ram_slots"], row["selected"]) for row in rows])))
