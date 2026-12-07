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

sys.path.insert(0, dirname(dirname(abspath(__file__))))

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
    resolved = splitter(exp=args.exp).split(datasets=present) if present else {"train": {}, "validation": {}}
    bad_folder = join(root, "bad_folder")
    for dataset in present:
        print(f"== {dataset}")
        for split in ("train", "validation"):
            manifest = resolved[split].get(dataset)
            if not manifest or not exists(manifest):
                report(False, f"{dataset}: no {split} manifest (got {manifest}); local sets need "
                              f"{conf.language}_{{train,validation,test}}_{conf.split_type}.json in manifests/")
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
