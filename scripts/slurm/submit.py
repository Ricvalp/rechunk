"""Print the entire allocation request by default. Submit only when explicitly requested."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess

from rechunk.artifacts import write_json
from rechunk.runner import Run

p = argparse.ArgumentParser()
p.add_argument("--plan", type=Path, required=True)
p.add_argument("--submit", action="store_true")
p.add_argument("--account", default=os.getenv("RECHUNK_ACCOUNT"))
p.add_argument("--partition", default=os.getenv("RECHUNK_PARTITION"))
p.add_argument("--gpu-partition", default=os.getenv("RECHUNK_GPU_PARTITION"))
p.add_argument("--gpu-resource", default="gpu:1")
p.add_argument("--wall", default="04:00:00")
p.add_argument("--cpus", type=int, default=4)
p.add_argument("--mem", default="16G")
a = p.parse_args()
run = Run(a.plan)
if run.final and a.submit and not (run.plan_path.parent / "frozen.json").is_file():
    p.error("record the development selection with rechunk freeze first")
layers = {}
for jid, j in run.jobs.items():
    stage = jid.rsplit("/", 1)[-1]
    layers.setdefault(stage, []).append(jid)
after = None
# Stable topological ordering of stage arrays, including task-specific visual fits.
order = []
while len(order) < len(layers):
    ready = [
        stage
        for stage, jobs in layers.items()
        if stage not in order
        and all(
            d.rsplit("/", 1)[-1] in order for jid in jobs for d in run.jobs[jid]["dependencies"]
        )
    ]
    if not ready:
        raise ValueError("cyclic array dependencies")
    order.extend(ready)
print(f"{len(run.jobs)} jobs. Estimated {run.plan['estimated']}. Configured caps {run.c['caps']}")
for stage in order:
    jobs = layers[stage]
    shard = write_json(run.plan_path.parent / "arrays" / (stage + ".json"), jobs).resolve()

    def submit(stage, jobs, shard):
        gpu = run.c["device"].startswith("cuda") and run.jobs[jobs[0]]["kind"] in (
            "wm",
            "policy",
            "recorded",
            "proposals",
        )
        cmd = [
            "sbatch",
            "--parsable",
            f"--job-name=rc-{stage}",
            f"--array=0-{len(jobs) - 1}%{run.c['caps']['max_concurrent_jobs']}",
            "--cpus-per-task",
            str(a.cpus),
            "--mem",
            a.mem,
            "--time",
            a.wall,
        ]
        for option, value in [
            ("--account", a.account),
            ("--partition", a.gpu_partition if gpu and a.gpu_partition else a.partition),
        ]:
            if value:
                cmd.extend((option, value))
        if gpu:
            cmd.extend(("--gres", a.gpu_resource))
        if after:
            cmd += ["--dependency=afterok:" + after]
        cmd += ["scripts/slurm/array.sh", str(run.plan_path), str(shard)]
        print(shlex.join(cmd))
        return (
            subprocess.check_output(cmd, text=True).strip().split(";")[0]
            if a.submit
            else f"<array-id-{stage}>"
        )

    after = submit(stage, jobs, shard)
