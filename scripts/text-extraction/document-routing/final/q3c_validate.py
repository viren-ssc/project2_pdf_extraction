"""Reproducible Q3C CPU-only synthetic scale and historical parity validation.

Each invocation is a fresh process so ru_maxrss includes setup and real work.
Artifacts stay under the supplied authorized validation root. No source writes.
"""

from __future__ import annotations
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import random
import resource
import shutil
import sys
import time
from pathlib import Path

from exact_hash_index import ExactHashIndex, ImageHashIndex


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def binary(i, n):
    return (i * ((1 << 256) // n)).to_bytes(32, "big")


def stats(root):
    files = [p for p in root.rglob("*") if p.is_file()]
    return {"disk_bytes": sum(p.stat().st_size for p in files), "files": len(files)}


def index_scale(args):
    root = args.root / f"{args.kind}-index-{args.count}"
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    cls = ExactHashIndex if args.kind == "pdf" else ImageHashIndex
    with cls(root / "hashes.sqlite") as index:

        def records():
            for i in range(args.count):
                value = (
                    {"unit": f"g0001-u{i//1000:05d}", "status": "planned"}
                    if args.kind == "pdf"
                    else {
                        "tar_shard": f"part-{i//100000:05d}.tar",
                        "tar_member": f"images/{binary(i,args.count).hex()}.png",
                        "size_bytes": 1024,
                        "offset_data": 512 + i % 100000 * 1536,
                        "sha256": binary(i, args.count).hex(),
                    }
                )
                yield binary(i, args.count), value

        index.merge_generation_delta(
            "generation-0001" if args.kind == "pdf" else "part-00000", records()
        )
        build = time.monotonic() - started
        build_rss = rss()
        rng = random.Random(1)
        probes = [rng.randrange(args.count) for _ in range(10000)]
        started = time.monotonic()
        for i in probes:
            assert index.contains(binary(i, args.count))
            assert not index.contains(
                (int.from_bytes(binary(i, args.count), "big") + 1).to_bytes(32, "big")
            )
        lookups = time.monotonic() - started
        boundaries = 0
        for prefix in [0, 1, 127, 128, 254, 255]:
            first = next(index.iterate_bucket(prefix), None)
            if first:
                assert first[0][0] == prefix
                assert index.contains(first[0])
                boundaries += 1
        index.merge_generation_delta(
            "duplicate",
            [
                (
                    binary(0, args.count),
                    (
                        {"changed": True}
                        if args.kind == "pdf"
                        else {**index.lookup(binary(0, args.count)), "changed": True}
                    ),
                )
            ],
        )
        assert "changed" not in index.lookup(binary(0, args.count))
        # Real update of 1% of index size (capped at 10k), distinct SHA keys.
        update_n = min(10000, max(1000, args.count // 100))
        started = time.monotonic()
        index.merge_generation_delta(
            "update",
            (
                (
                    (int.from_bytes(binary(i, args.count), "big") + 2).to_bytes(
                        32, "big"
                    ),
                    (
                        {"status": "planned", "unit": "delta"}
                        if args.kind == "pdf"
                        else {
                            **index.lookup(binary(i, args.count)),
                            "sha256": (int.from_bytes(binary(i, args.count), "big") + 2)
                            .to_bytes(32, "big")
                            .hex(),
                            "tar_member": "images/"
                            + (int.from_bytes(binary(i, args.count), "big") + 2)
                            .to_bytes(32, "big")
                            .hex()
                            + ".png",
                        }
                    ),
                )
                for i in range(update_n)
            ),
        )
        update = time.monotonic() - started
        assert index.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    return {
        "mode": "index",
        "kind": args.kind,
        "records": args.count,
        **stats(root),
        "build_seconds": build,
        "build_records_per_second": args.count / build,
        "lookup_seconds": lookups,
        "lookups_per_second": 20000 / lookups,
        "build_peak_rss_mib": build_rss,
        "peak_rss_mib": rss(),
        "merge_records_per_second": update_n / update,
        "bucket_boundaries_tested": boundaries,
    }


def planning_scale(args):
    from work_units import plan_generation, write_json

    root = args.root / f"planning-{args.count}"
    root.mkdir(parents=True, exist_ok=False)
    unique = 1 if args.single_document else args.count * 4 // 5
    known = 0 if args.single_document else unique // 16
    write_json(
        root / "plan/generation-0001.json", {"generation": 1, "units": [], "shards": []}
    )
    with ExactHashIndex(root / "plan/pdf-exact.sqlite") as index:
        index.merge_generation_delta(
            "generation-0001",
            (
                (
                    hashlib.sha256(str(i).encode()).digest(),
                    {"unit": f"g0001-u{i//1000:05d}", "status": "planned"},
                )
                for i in range(known)
            ),
        )
    shard = root / "discovery/synthetic.jsonl"
    shard.parent.mkdir()
    started = time.monotonic()
    with shard.open("w") as handle:
        for i in range(args.count):
            doc = i % unique
            entry = {
                "type": "candidate",
                "kind": "zip_member" if i % 7 == 0 else "pdf",
                "sha256": hashlib.sha256(str(doc).encode()).hexdigest(),
                "archive": f"archive-{i//10000:04d}.warc",
                "record_offset": i * 512,
                "url": f"https://source/{i}",
                "zip_member": f"folder/{doc}.pdf" if i % 7 == 0 else None,
                "size_bytes": 12345,
            }
            handle.write(json.dumps(entry) + "\n")
    generation_seconds = time.monotonic() - started
    started = time.monotonic()
    manifest = plan_generation(root, 2, [shard], 1000)
    elapsed = time.monotonic() - started
    assert manifest["unique_documents"] == unique
    assert manifest["source_occurrences"] == args.count
    assert manifest["duplicates_of_earlier_generations"] == known
    return {
        "mode": "planning",
        "candidates": args.count,
        "seconds": elapsed,
        "records_per_second": args.count / elapsed,
        "generation_seconds": generation_seconds,
        "peak_rss_mib": rss(),
        **stats(root),
        "manifest": manifest,
    }


def original_module(base, name):
    spec = importlib.util.spec_from_file_location(
        "q3c_original_" + name, base / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalized_row(row):
    row = dict(row)
    row.pop("committed_epoch", None)
    visuals = json.loads(row["visuals_json"])
    for visual in visuals:
        if visual.get("asset"):
            visual["asset"].pop("tar_shard", None)
    row["visuals_json"] = json.dumps(visuals, sort_keys=True)
    row["assets"] = [
        {k: v for k, v in asset.items() if k != "tar_shard"} for asset in row["assets"]
    ]
    return row


def real_inputs():
    import dataset_output as out
    from publication_manifest import load_publication_manifest

    roots = [
        Path("/gpfs/fs7/ssc/ssc_dsai/.cache/project2-s1/scale1"),
        Path("/gpfs/fs7/ssc/ssc_dsai/.cache/project2-q2-validation/root"),
    ]
    found = []
    for root in roots:
        manifest = load_publication_manifest(root / "dataset/published.json")
        for shard in manifest["shards"]:
            path = root / "dataset/documents" / f"{shard['shard']}.parquet"
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(path)
            target = None
            for number, batch in enumerate(
                parquet.iter_batches(batch_size=1, columns=["assets"])
            ):
                if batch.column(0)[0].as_py():
                    target = number
                    break
            if target is not None:
                # Old full-shard dictionaries may be large. Read one column at
                # a time during fixture selection; production reads segments.
                row = {}
                for column in parquet.schema_arrow.names:
                    for number, batch in enumerate(
                        parquet.iter_batches(batch_size=1, columns=[column])
                    ):
                        if number == target:
                            row[column] = batch.column(0)[0].as_py()
                            break
                found.append((root / "dataset", row))
            if found and found[-1][0] == root / "dataset":
                break
    if len(found) != 2:
        raise ValueError("Could not find real retained S1 and Q2 assets")
    return found


def publisher_worker(root, entries, baseline, connection):
    import dataset_output as out

    if baseline:
        out = original_module(Path(baseline), "dataset_output")
        entries = [
            (u, f, json.loads((f / "manifest.json").read_text())) for u, f, _ in entries
        ]
    start = time.monotonic()
    result = out.publish_shard(
        Path(root), "part-00000", entries, {} if baseline else None
    )
    connection.send((result, time.monotonic() - start, rss()))
    connection.close()


def measured_publish(root, entries, baseline=None):
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(
        target=publisher_worker,
        args=(str(root), entries, str(baseline) if baseline else None, sender),
    )
    child.start()
    sender.close()
    result = receiver.recv()
    child.join()
    if child.exitcode != 0:
        raise RuntimeError(f"Publisher worker failed: {child.exitcode}")
    return result


def publisher_scale(args):
    import copy
    import dataset_output as out
    import pyarrow.parquet as pq
    from work_units import write_json

    root = args.root / f"publication-{args.count}"
    root.mkdir(parents=True, exist_ok=False)
    inputs = real_inputs()
    # Real bytes are read from historical roots, copied into fresh segment TARs.
    entries = []
    asset_bytes = 0
    started = time.monotonic()
    for part, (dataset, template) in enumerate(inputs):
        folder = root / f"inputs/segment-{part}"
        folder.mkdir(parents=True)
        members = {}
        for asset in template["assets"]:
            data = out.read_asset(
                dataset / "assets" / asset["tar_shard"], asset["tar_member"]
            )
            assert hashlib.sha256(data).hexdigest() == asset["sha256"]
            members[asset["tar_member"]] = data
        index = out.write_tar(folder / "source.tar", members)
        asset_bytes += sum(len(v) for v in members.values())
        n = args.count // 2 + (args.count % 2 if part == 0 else 0)

        def rows():
            for i in range(n):
                row = copy.deepcopy(template)
                row["document_id"] = hashlib.sha256(f"{part}:{i}".encode()).hexdigest()
                row["work_unit"] = f"real-{part}"
                yield row

        out.write_parquet(folder / "source.parquet", rows(), out.DOCUMENT_SCHEMA)

        def provenance():
            for i in range(n):
                for source in template["sources"]:
                    yield {
                        "document_id": hashlib.sha256(
                            f"{part}:{i}".encode()
                        ).hexdigest(),
                        "work_unit": f"real-{part}",
                        "duplicate": False,
                        **source,
                    }

        nprov = out.write_parquet(
            folder / "source.provenance.parquet", provenance(), out.PROVENANCE_SCHEMA
        )
        descriptor = {
            "segment": f"seg-{part:05d}",
            "documents_file": "source.parquet",
            "provenance_file": "source.provenance.parquet",
            "tar_file": "source.tar",
            "asset_index": index,
            "provenance_rows": nprov,
        }
        write_json(folder / "manifest.json", descriptor)
        entries.append(
            (
                f"real-{part}",
                folder,
                {"segment": descriptor["segment"], "manifest_file": "manifest.json"},
            )
        )
    setup = time.monotonic() - started
    if args.prepare_only:
        return {
            "mode": "publication-prepare",
            "documents": args.count,
            "seconds": setup,
            "peak_rss_mib": rss(),
        }
    start_rss = rss()
    result, elapsed, peak = measured_publish(root / "dataset", entries)
    parquet = pq.ParquetFile(root / "dataset/documents/part-00000.parquet")
    sizes = [
        parquet.metadata.row_group(i).num_rows
        for i in range(parquet.metadata.num_row_groups)
    ]
    assert parquet.metadata.num_rows == args.count and max(sizes) <= out.ROW_BATCH_SIZE
    # Exact row parity against the original source rows, excluding only TAR locator.
    compared = 0
    current = iter(out.parquet_rows(root / "dataset/documents/part-00000.parquet", 8))
    for _, folder, _ in entries:
        for old in out.parquet_rows(folder / "source.parquet", 8):
            assert normalized_row(old) == normalized_row(next(current))
            compared += 1
    write_json(
        root / "dataset/published.json",
        {"shards": [result], "publication_layout": out.PUBLICATION_LAYOUT},
    )
    reuse = out.publish_shard(root / "dataset", "part-00001", entries)
    assert reuse["assets"] == 0
    old_seconds = None
    old_rss = None
    old_tar_mbps = None
    if args.count <= 1000:
        old = original_module(args.baseline, "dataset_output")
        expanded = [
            (u, f, json.loads((f / "manifest.json").read_text())) for u, f, _ in entries
        ]
        old_result, old_seconds, old_rss = measured_publish(
            root / "old-dataset", entries, args.baseline
        )
        for a, b in zip(
            out.parquet_rows(root / "dataset/documents/part-00000.parquet", 8),
            out.parquet_rows(root / "old-dataset/documents/part-00000.parquet", 8),
        ):
            assert normalized_row(a) == normalized_row(b)
        old_tar_mbps = asset_bytes / 1e6 / old_seconds
    return {
        "mode": "publication",
        "documents": args.count,
        "seconds": elapsed,
        "setup_seconds": setup,
        "rows_per_second": args.count / elapsed,
        "tar_input_megabytes_per_second": asset_bytes / 1e6 / elapsed,
        "row_group_sizes": sizes,
        "peak_rss_mib": peak,
        "setup_peak_rss_mib": start_rss,
        "reuse_assets": reuse["assets"],
        "parity_rows": compared,
        "old_seconds": old_seconds,
        "old_peak_rss_mib": old_rss,
        "old_tar_input_megabytes_per_second": old_tar_mbps,
        **stats(root),
        "result": result,
    }


def parity(args):
    from work_units import plan_generation, read_jsonl, WorkUnit, unit_ids

    old = original_module(args.baseline, "work_units")
    results = []
    for label, source in [
        ("s1", Path("/gpfs/fs7/ssc/ssc_dsai/.cache/project2-s1/dev1")),
        ("q2", Path("/gpfs/fs7/ssc/ssc_dsai/.cache/project2-q2-validation/root")),
    ]:
        original = json.loads((source / "plan/generation-0001.json").read_text())
        shards = [Path(s) for s in original["shards"]]
        if not all(p.exists() for p in shards):
            shards = list((source / "discovery").rglob("*.jsonl"))
        roots = [args.root / f"parity-{label}-{version}" for version in ["old", "new"]]
        plans = []
        times = []
        for module, root in zip([old, sys.modules["work_units"]], roots):
            start = time.monotonic()
            plan = module.plan_generation(root, 1, shards, original["unit_size"])
            times.append(time.monotonic() - start)
            plans.append(plan)
        for key in [
            "source_occurrences",
            "unique_documents",
            "new_documents",
            "duplicates_of_earlier_generations",
            "rejected_candidates",
        ]:
            assert plans[0][key] == plans[1][key], key
        assert list(unit_ids(plans[0])) == list(unit_ids(plans[1]))
        for unit_id in unit_ids(plans[0]):
            assert (
                WorkUnit(roots[0], unit_id).documents()
                == WorkUnit(roots[1], unit_id).documents()
            )
        # A second synthetic stream duplicates the real discovered identities and ZIP sources.
        for module, root, plan in zip([old, sys.modules["work_units"]], roots, plans):
            shard = root / "discovery/duplicate.jsonl"
            shard.parent.mkdir(parents=True, exist_ok=True)
            with shard.open("w") as handle:
                for unit_id in unit_ids(plan):
                    for doc in WorkUnit(root, unit_id).documents():
                        for occurrence in doc["sources"]:
                            handle.write(
                                json.dumps(
                                    {
                                        "type": "candidate",
                                        "kind": (
                                            "zip_member"
                                            if occurrence.get("zip_member")
                                            else "pdf"
                                        ),
                                        **occurrence,
                                    }
                                )
                                + "\n"
                            )
            second = module.plan_generation(root, 2, [shard], original["unit_size"])
        for unit_id in unit_ids(second):
            assert (
                WorkUnit(roots[0], unit_id).documents()
                == WorkUnit(roots[1], unit_id).documents()
            )
        results.append(
            {
                "root": label,
                "counts": plans[1],
                "old_seconds": times[0],
                "new_seconds": times[1],
            }
        )
    return {"mode": "parity", "results": results, "peak_rss_mib": rss()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["index", "planning", "publication", "parity"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--single-document", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--kind", choices=["pdf", "image"], default="pdf")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path(
            "/gpfs/fs7/ssc/ssc_dsai/.cache/project2-q3c-validation/baseline-source/scripts/text-extraction/document-routing/final"
        ),
    )
    args = parser.parse_args()
    os.umask(0o077)
    args.root.mkdir(parents=True, exist_ok=True)
    result = {
        "index": index_scale,
        "planning": planning_scale,
        "publication": publisher_scale,
        "parity": parity,
    }[args.mode](args)
    name = (
        f"{args.mode}-{args.kind}-{args.count}"
        if args.mode == "index"
        else f"{args.mode}-{args.count}"
    )
    (args.root / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
