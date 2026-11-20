"""Reconstruct the fixed survey frame without reading any simulator outcomes."""

from collections import Counter
from pathlib import Path

from rechunk.artifacts import read, write_json
from rechunk.data import Dataset
from rechunk.evaluation.common import case_list, phase


def cohort_frame(ds, cfg, split):
    counts = Counter()
    for eid in ds.split[split]:
        e = ds.episode(eid)
        K, H, L, B, F = [cfg[k] for k in ("K", "H", "L", "B", "L_f")]
        upper = min(len(e.obs) - K - H, len(e.obs) - 1 - K - B - F)
        for t in range(K * ((L - 1 + K - 1) // K), upper + 1, K):
            counts[phase(ds.task, e, t)] += 1
    return dict(counts)


def export(run):
    output = {}
    for j in run.jobs.values():
        if j["kind"] != "proposals" or run.record(j["id"])["status"] != "completed":
            continue
        task, seed = j["task"], j["seed"]
        ds = Dataset.open(run.root, task, run.c.get("train_limit"))
        for split in ("train", "test" if run.final else "validation"):
            source = run.output(j["id"], split)
            frozen = read(source)
            records = case_list(
                ds,
                split,
                len(frozen),
                run.c["condition"],
                20261121 if split == "test" else 1301 + seed,
            )
            same = all(
                (r["episode_id"], r["t"], r["phase"]) == (p["episode_id"], p["t"], p["phase"])
                for r, p in zip(records, frozen, strict=True)
            )
            if not same:
                raise ValueError("reconstructed cohort differs from frozen sampling")
            counts = cohort_frame(ds, run.c["condition"], split)
            output[f"{task}/{seed}/{split}"] = dict(
                available=counts,
                selected=Counter(x["phase"] for x in records),
                raw_proportions={k: v / sum(counts.values()) for k, v in counts.items()},
                rows=records,
                interpretation="Episode-first stratified design. Per-draw probabilities are conditional on the realized sampling history. Unweighted summaries describe the sampled cohort.",
            )
    return write_json(run.root / "reports" / run.run_id / "cohort-sampling.json", output)


if __name__ == "__main__":
    import argparse
    from rechunk.runner import Run

    a = argparse.ArgumentParser()
    a.add_argument("--plan", type=Path, required=True)
    print(export(Run(a.parse_args().plan)))
