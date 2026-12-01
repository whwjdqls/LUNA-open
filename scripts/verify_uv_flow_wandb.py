"""Read-only verification of the original pinned UV runs' full validation and searchable image tables."""
import argparse
import base64
import hashlib
import json
import math
from statistics import mean
from pathlib import Path
import tempfile

import wandb

PREFIX = "validation/1ref/"
METRICS = ("psnr", "ssim", "lpips", "l1", "mask_iou")
FIXED_IDS = ("100850", "100856", "100857", "100870")
TABLE = PREFIX + "fixed_outfit_index"
MEDIA = PREFIX + "fixed_examples"
TABLE_PATH = TABLE + ".table.json"
FIXED_SHA = "e8c5637edbf64f1d089ed4146cdca3fd25c020a50b0737a316b78c858e55f18e"
PROTOCOL_SHA = "61e4f8ed7335e228aaee6ef97bbbef8d09a6ceecff0cfc831e67eb7a0b73929a"


def load(path):
    return json.loads(path.read_text())


def events(run, step, keys):
    history = run.scan_history(keys=["optimizer_step", *keys], page_size=10000, use_cache=False)
    return [r for r in history if r["optimizer_step"] == step]


def verify(api, output, step):
    name = output.name
    folder = output / "evaluation-1ref" / f"{step:06d}"
    if not (folder / "summary.json").is_file():
        raise RuntimeError(f"{name} {step} is awaiting the full local validation summary")
    provenance, summary = load(folder / "provenance.json"), load(folder / "summary.json")
    fixed = Path(provenance["fixed_validation_file"])
    assert hashlib.sha256(fixed.read_bytes()).hexdigest() == FIXED_SHA
    choices = load(fixed)["outfits"]
    ids = set(choices)
    assert len(ids) == 666
    assert provenance["step"] == step and provenance["evaluation_id"] == summary["evaluation_id"]
    assert summary["complete"] and summary["full_split"]
    assert summary["step"] == step and summary["outfits"] == len(ids) and summary["views"] == 12*len(ids)
    assert summary["reference_count"] == 1 and summary["protocol_sha256"] == PROTOCOL_SHA
    assert summary["fixed_validation_sha256"] == FIXED_SHA
    assert len(summary["subject_ids"]) == len(ids) and set(summary["subject_ids"]) == ids
    all_means = {key: [] for key in METRICS}
    scored = {p.stem for p in (folder / "outfits").glob("*.json")}
    assert scored == ids and set(summary["per_scene"]) == ids
    target_count = 0
    for oid in sorted(ids):
        record = load(folder / "outfits" / f"{oid}.json")
        frames = record["frames"]
        assert record["step"] == step and record["outfit"] == oid and record["evaluation_id"] == summary["evaluation_id"]
        assert record["reference"] == choices[oid]["references"][0]
        assert len(frames) == 12 and {r["scene"] for r in frames} == {oid}
        views = {(r["camera"], r["time"]) for r in frames}
        assert views == set(map(tuple, choices[oid]["targets"])) and len(views) == 12
        target_count += len(views)
        for key in METRICS:
            value = mean(r["metrics"][key] for r in frames)
            assert math.isclose(value, summary["per_scene"][oid][key], abs_tol=1e-7, rel_tol=0)
            all_means[key].append(value)
    assert target_count == 7992
    files = {oid: folder / f"{oid}.png" for oid in FIXED_IDS}
    info = load(output / "wandb-run.json")
    assert (info["entity"], info["project"]) == ("jungbinc-upenn", "luna-identity")
    run = api.run("/".join(info[k] for k in ("entity", "project", "id")))
    image_events = events(run, step, [MEDIA])
    assert len(image_events) == 1
    media = image_events[0][MEDIA]
    assert media["count"] == len(media["captions"]) == len(media["filenames"]) == 4
    for oid, cap, filename in zip(FIXED_IDS, media["captions"], media["filenames"], strict=True):
        assert f"Outfit {oid}" in cap and f"{step:,}" in cap
        with tempfile.TemporaryDirectory() as tmp:
            with run.file(filename).download(root=tmp) as fh:
                assert Path(fh.name).read_bytes() == files[oid].read_bytes()
    agg = events(run, step, [PREFIX+"outfit_count", PREFIX+"view_count", *(PREFIX+k for k in METRICS)])
    assert len(agg) == 1, (name, "complete scalar events", len(agg))
    agg = agg[0]
    assert agg[PREFIX+"outfit_count"] == 666 and agg[PREFIX+"view_count"] == 7992
    for key in METRICS:
        assert math.isclose(mean(all_means[key]), summary["mean_over_scenes"][key], abs_tol=1e-7, rel_tol=0)
        assert math.isclose(agg[PREFIX+key], summary["mean_over_scenes"][key], abs_tol=1e-7, rel_tol=0)
    index_rows = events(run, step, [TABLE])
    assert len(index_rows) == 1 and index_rows[0][TABLE]["nrows"] == 4
    desc = index_rows[0][TABLE]
    with tempfile.TemporaryDirectory() as tmp:
        with run.file(desc["path"]).download(root=tmp) as fh:
            table_run_file = json.load(fh)
    assert table_run_file["columns"] == ["Outfit ID", "Optimizer step", "Panel"]
    expected_order = [r[:2] for r in table_run_file["data"]]
    assert [r[0] for r in expected_order] == list(FIXED_IDS)
    assert all(r[1] == step for r in expected_order)

    for art in run.logged_artifacts(per_page=20):
        if art.type != "run_table" or TABLE_PATH not in art.manifest.entries or len(art.manifest.entries) != 5:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            doc = load(Path(art.get_entry(TABLE_PATH).download(root=tmp)))
        rows = doc["data"]
        if [r[:2] for r in rows] != expected_order:
            continue
        assert doc["columns"] == table_run_file["columns"]
        for oid, checkpoint, cell in rows:
            assert checkpoint == step and cell["_type"] == "image-file"
            content = files[oid].read_bytes()
            assert cell["sha256"] == hashlib.sha256(content).hexdigest()
            entry = art.get_entry(cell["path"])
            assert entry.size == len(content) and entry.digest == base64.b64encode(hashlib.md5(content).digest()).decode()
        return {"run": name, "wandb_id": run.id, "checkpoint": step, "qualitative_ids": list(FIXED_IDS), "scored_subjects": len(scored),
                "searchable_outfits_with_verified_image_bytes": len(rows), "table_artifact": art.qualified_name,
                "target_views": agg[PREFIX+"view_count"], "metrics": {k: agg[PREFIX+k] for k in METRICS}}
    raise RuntimeError(f"{name} {step} is awaiting its complete W&B image-bearing artifact")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True, help="Training output containing wandb-run.json")
    ap.add_argument("--step", type=int, required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Verification requires Python assertions to be enabled")
    print(json.dumps(verify(wandb.Api(timeout=90), args.output, args.step), indent=2))
