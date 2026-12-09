"""Where a finished run's errors come from, scored exactly like fair_eval (same normalizer, same
number-verbalization setting as the run):

  python evaluations/error_profile.py runs/hungarian_yodas_test/whisper_ft_full_plain [more run dirs ...]

For each run it prints
  - N-WER and S/D/I split by audio length (<= 30 s, > 30 s: only the first 30 s is decoded) and for
    outputs that hit the token cap,
  - how often the hypothesis is much longer than the reference, and how often it repeats a 3-gram 3+ times,
  - the most frequent inserted, deleted and substituted words on the <= 30 s utterances,
  - the worst <= 30 s utterances and a few capped outputs.
"""
import argparse
import os
import sys
from collections import Counter
from os.path import abspath, dirname

sys.path.insert(0, dirname(dirname(abspath(__file__))))

import jiwer  # noqa: E402
import numpy as np  # noqa: E402

from evaluations import fair_eval as fe  # noqa: E402


def repeats_ngram(words, n=3, times=3):
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return bool(grams) and max(grams.values()) >= times


def error_words(pairs):
    """Counters of inserted, deleted and substituted (ref -> hyp) words over normalized (ref, hyp) pairs."""
    inserted, deleted, substituted = Counter(), Counter(), Counter()
    for ref, hyp in pairs:
        if not ref:
            continue
        if not hyp:
            deleted.update(ref.split())
            continue
        out = jiwer.process_words(ref, hyp)
        ref_words, hyp_words = out.references[0], out.hypotheses[0]
        for chunk in out.alignments[0]:
            r = ref_words[chunk.ref_start_idx:chunk.ref_end_idx]
            h = hyp_words[chunk.hyp_start_idx:chunk.hyp_end_idx]
            if chunk.type == "insert":
                inserted.update(h)
            elif chunk.type == "delete":
                deleted.update(r)
            elif chunk.type == "substitute":
                substituted.update(f"{a} -> {b}" for a, b in zip(r, h))
    return inserted, deleted, substituted


def bucket_line(name, counts, mask, records):
    rows = counts[mask]
    n_ref = int(rows[:, 3].sum())
    wer = rows[:, :3].sum() / n_ref if n_ref else float("nan")
    errors = int(rows[:, :3].sum())
    caps = sum(bool(r.get("hit_cap")) for r, m in zip(records, mask) if m)
    return (f"{name:<14}{int(mask.sum()):>7}{n_ref:>9}{100 * wer:>8.2f}{int(rows[:, 0].sum()):>7}"
            f"{int(rows[:, 1].sum()):>7}{int(rows[:, 2].sum()):>7}{errors:>8}{caps:>6}")


def profile(run_dir, top=15, examples=3):
    config, records = fe.load_run(run_dir)
    verbalize = fe.run_verbalizes(config)
    counts = fe.utterance_table(records, verbalize)["n_wer"]
    refs = [fe.normalize_nwer(r["reference_raw"], verbalize) for r in records]
    hyps = [fe.normalize_nwer(r.get("hypothesis_raw") or "", verbalize) for r in records]
    short = np.array([r["duration"] <= fe.MAX_AUDIO_S for r in records])
    capped = np.array([bool(r.get("hit_cap")) for r in records])

    print(f"\n######## {run_dir}  [{config['system']}, {config['decoding']['preset']}, "
          f"numbers verbalized: {'yes' if verbalize else 'no'}]")
    print(f"{'bucket':<14}{'utts':>7}{'refwords':>9}{'N-WER':>8}{'sub':>7}{'del':>7}{'ins':>7}{'errors':>8}{'cap':>6}")
    total_errors = counts[:, :3].sum()
    for name, mask in (("all", np.ones(len(records), bool)), ("<= 30 s", short), ("> 30 s", ~short),
                       ("<= 30 s, cap", short & capped), ("> 30 s, cap", ~short & capped)):
        if mask.any():
            print(bucket_line(name, counts, mask, records))
    if (~short).any() and total_errors:
        print(f"> 30 s utterances: {100 * (~short).mean():.1f}% of utterances, "
              f"{100 * counts[~short, :3].sum() / total_errors:.1f}% of all errors")

    ratios = np.array([len(h.split()) / max(1, len(r.split())) for r, h in zip(refs, hyps)])
    loops_hyp = np.array([repeats_ngram(h.split()) for h in hyps])
    loops_ref = np.array([repeats_ngram(r.split()) for r in refs])
    for name, mask in (("<= 30 s", short), ("> 30 s", ~short)):
        if mask.any():
            print(f"{name}: median hyp/ref length {np.median(ratios[mask]):.2f}, hyp > 1.2x ref in "
                  f"{100 * (ratios[mask] > 1.2).mean():.1f}%, repeated 3-gram (3+ times) in hyp "
                  f"{100 * loops_hyp[mask].mean():.1f}% vs ref {100 * loops_ref[mask].mean():.1f}%")

    inserted, deleted, substituted = error_words([(r, h) for r, h, s in zip(refs, hyps, short) if s])
    for title, counter in (("inserted", inserted), ("deleted", deleted), ("substituted", substituted)):
        total = sum(counter.values())
        listing = ", ".join(f"{w} ({c})" for w, c in counter.most_common(top))
        print(f"\ntop {title} words on <= 30 s ({total} in all): {listing}")

    errors = counts[:, :3].sum(1)
    worst = [i for i in np.argsort(-errors) if short[i]][:examples]
    shown = [("worst <= 30 s", i) for i in worst] + [("capped", i) for i in np.flatnonzero(capped)[:examples]]
    for label, i in shown:
        r = records[i]
        print(f"\n[{label}] {r['id']}  {r['duration']:.1f} s  errors {int(errors[i])} / {int(counts[i, 3])} ref words")
        print(f"  REF: {refs[i][:300]}")
        print(f"  HYP: {hyps[i][:300]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--top", type=int, default=15, help="words listed per error type")
    parser.add_argument("--examples", type=int, default=3, help="utterances printed per kind")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        if not os.path.exists(os.path.join(run_dir, "predictions.jsonl")):
            print(f"skipping {run_dir}: no predictions.jsonl")
            continue
        profile(run_dir, args.top, args.examples)


if __name__ == "__main__":
    main()
