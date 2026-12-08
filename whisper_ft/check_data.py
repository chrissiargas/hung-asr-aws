"""Pre-flight check for whisper_ft/train.py on a new machine: resolves the data exactly as training will
(same config, same splitter, same blacklist paths) without loading audio, and reports what is missing.

  python whisper_ft/check_data.py --exp 2 --datasets common_voice fleurs ... --filters duration length text

Exit code 0 = training can start; 1 = something below is marked FAIL.
"""
import argparse
import json
import os
import sys
from os.path import abspath, dirname, exists, join

REPO = dirname(dirname(abspath(__file__)))
sys.path.insert(0, REPO)

from config.parser import Parser  # noqa: E402
from config.paths import path_map, remap  # noqa: E402


def first_audio(manifest):
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                return remap(json.loads(line).get("audio_filepath"))
    return None


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def audio_paths(manifest):
    with open(manifest, encoding="utf-8") as f:
        return [json.loads(line).get("audio_filepath") for line in f if line.strip()]


def split_overlaps(manifests):
    """{(split_a, split_b): number of audio files listed in both} for every pair of split manifests.

    The manifests are the only thing that separates the splits: the local (dataocean/datatang) sets keep
    the clips of all three splits in one `{language}_train_clips/` folder, so a wrong or missing split
    file silently puts held-out audio into training."""
    paths = {split: set(audio_paths(manifest)) for split, manifest in manifests.items()}
    names = sorted(paths)
    return {(a, b): len(paths[a] & paths[b]) for i, a in enumerate(names) for b in names[i + 1:]}


def is_local(dataset):
    return "dataocean" in dataset or "datatang" in dataset  # the rule preprocessing/split.py uses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", type=int, default=0)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--filters", nargs="+", default=["duration", "length", "text"])
    parser.add_argument("--model_name", default="openai/whisper-large-v3")
    args = parser.parse_args()

    failed = []

    def report(ok, message):
        print(f"{'ok  ' if ok else 'FAIL'}  {message}")
        if not ok:
            failed.append(message)

    conf = Parser()
    conf.get_args(args.exp)
    print(f"ASR_PATH_MAP: {path_map() or 'unset'}")
    print(f"config exp {args.exp}: dataset_path={conf.dataset_path} hf_cache={conf.hf_cache}")
    report(not conf.splitting, "main_args.splitting is false (true would rewrite the split files on every rank)")
    if conf.splitting:
        return 1

    base = Parser()
    base.get_args()  # set_environment() takes HF_HOME from my_config.yaml, whatever --exp is
    hub = join(base.hf_cache, "hub", "models--" + args.model_name.replace("/", "--"), "snapshots")
    report(exists(hub) and any(os.scandir(hub)), f"{args.model_name} in the HF cache of my_config.yaml ({hub})")
    checkpoints = join(os.path.expanduser("~"), conf.dual_fuse_args.checkpoint_path)
    try:
        os.makedirs(checkpoints, exist_ok=True)
    except OSError:
        pass
    report(os.access(checkpoints, os.W_OK), f"checkpoint folder writable: {checkpoints}")

    from preprocessing.split import splitter

    root = join(os.path.expanduser("~"), conf.dataset_path, conf.language)
    present = [d for d in args.datasets if os.path.isdir(join(root, d, "manifests"))]
    for dataset in sorted(set(args.datasets) - set(present)):
        report(False, f"{dataset}: no folder {join(root, dataset, 'manifests')}")
    resolved = splitter(exp=args.exp).split(datasets=present) if present else {}
    resolved = {split: resolved.get(split, {}) for split in ("train", "validation", "test")}
    bad_folder = join(root, "bad_folder")
    for dataset in present:
        print(f"== {dataset}")
        found = {split: resolved[split][dataset] for split in resolved
                 if resolved[split].get(dataset) and exists(resolved[split][dataset])}
        if is_local(dataset):
            # all three splits share one clips folder, so only the split manifests keep test audio out
            train = found.get("train", "")
            report(bool(train) and os.path.basename(train) != f"{conf.language}.json",
                   f"{dataset}: train uses a split manifest (got {train or None}), not the unsplit "
                   f"{conf.language}.json that also holds the validation and test clips")
            full = join(root, dataset, "manifests", f"{conf.language}.json")
            if len(found) == 3 and exists(full):
                rows, total = sum(count_lines(m) for m in found.values()), count_lines(full)
                if rows != total:
                    print(f"note  {dataset}: the three splits hold {rows} rows, {conf.language}.json holds {total} "
                          f"(the splits were not made from this file)")
            report("test" in found, f"{dataset}: test split manifest present, so the held-out clips are known")
        for (a, b), shared in split_overlaps(found).items():
            report(shared == 0, f"{dataset}: {a} and {b} manifests share {shared} audio files")
        frozen = join(REPO, "manifests", f"{conf.language}_{dataset.replace('speech_massive', 'massive')}_test.jsonl")
        if "train" in found and exists(frozen):
            shared = len(set(audio_paths(found["train"])) & set(audio_paths(frozen)))
            report(shared == 0, f"{dataset}: train manifest and frozen test manifest {frozen} share {shared} audio files")
        for split in ("train", "validation"):
            manifest = found.get(split)
            if not manifest:
                manifest = resolved[split].get(dataset)
                report(False, f"{dataset}: no {split} manifest (got {manifest}); local sets need "
                              f"{conf.language}_{{train,validation,test}}_{conf.split_type}.json (or all three "
                              f"{conf.language}_{{train,validation,test}}.json) in manifests/")
                continue
            audio = first_audio(manifest)
            report(True, f"{dataset} {split}: {count_lines(manifest)} rows in {manifest}")
            report(bool(audio) and exists(audio), f"{dataset} {split}: first audio file resolves ({audio})")
            for name in args.filters:
                blacklist = join(bad_folder, dataset, split, f"bad_by_{name}.csv")
                report(exists(blacklist), f"{dataset} {split}: blacklist {blacklist}")

    print()
    print("all checks passed" if not failed else f"{len(failed)} check(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
