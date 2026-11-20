import json
import sys
from pathlib import Path
from rechunk.runner import Run

plan, shard, idx = sys.argv[1:]
jobs = json.loads(Path(shard).read_text())
Run(plan).run(jobs[int(idx)])
