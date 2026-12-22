"""Commands for linking records and reporting how well the links work."""

from __future__ import annotations

import argparse
import math
import re
import sys
import warnings
from pathlib import Path

import pandas as pd

from jevkit_runtime.cli import parse_budget

from . import __version__
from .core import PROVIDERS
from .fields import check_columns, ids, parse_on
from .io import FORMATS, read_table, stata_value_labels, write_table

_BLOCK_FORMS = ("ngrams:name:10, ngrams-reverse:name:10, embeddings:name:10, ngrams:name+city:20, exact:state, initials:name, "
                "window:year:1, window:published=occurred:0..3d, within:state:ngrams:name:10")
DEFAULT_BUDGET = 5.0  # dollars, per run: record linkage bills per candidate pair
_HOW = ("one-to-one", "many-to-one", "one-to-many", "many-to-many")
_NUMBER = r"[+-]?\d+(?:\.\d+)?"
_WINDOW = re.compile(rf"(?:(?P<low>{_NUMBER})\.\.(?P<high>{_NUMBER})|(?P<tolerance>{_NUMBER}))"
                     r"(?P<unit>[wdhms])?")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


def _column(value: str, *, unpaired: bool = False) -> str | tuple[str | None, str | None]:
    """name, left=right, or for --on only: left= (left records only) and =right (right records only)."""
    parts = value.split("=")
    blank = [not part.strip() for part in parts]
    if len(parts) == 2 and unpaired and sum(blank) == 1:
        return (None, parts[1]) if blank[0] else (parts[0], None)
    if len(parts) not in (1, 2) or any(blank):
        forms = ("name, left_column=right_column, left_column= or =right_column" if unpaired
                 else "name or left_column=right_column")
        raise ValueError(f"column {value!r}: use {forms}")
    return parts[0] if len(parts) == 1 else (parts[0], parts[1])


def _block_spec(value: str) -> tuple[str, list, dict]:
    """(kind, columns, options). A within rule wraps the rule that follows its columns."""
    parts = value.split(":")
    try:
        kind, options = parts[0], {}
        if kind == "ngrams-reverse":  # each right record's nearest left records
            kind, options["reverse"] = "ngrams", True
        if kind in ("ngrams", "embeddings") and len(parts) == 3:
            if not parts[2].isascii() or not parts[2].isdigit() or int(parts[2]) < 1:
                raise ValueError
            options["k"] = int(parts[2])
        elif kind == "window" and len(parts) == 3:
            found = _WINDOW.fullmatch(parts[2])
            if not found or not parts[2].isascii():
                raise ValueError
            if found["tolerance"] is not None:
                options["tolerance"] = float(found["tolerance"])
                if options["tolerance"] < 0:
                    raise ValueError
            else:
                options["between"] = (float(found["low"]), float(found["high"]))
                if options["between"][0] > options["between"][1]:
                    raise ValueError
            options["unit"] = found["unit"]
        elif kind == "within" and len(parts) >= 4:
            options["child"] = _block_spec(":".join(parts[2:]))
        elif not (kind in ("exact", "initials") and len(parts) == 2):
            raise ValueError
        columns = [_column(item) for item in parts[1].split("+")]
        if kind in ("initials", "window") and len(columns) != 1:
            raise ValueError
        return kind, columns, options
    except ValueError:
        raise ValueError(f"--block {value!r}: accepted forms are {_BLOCK_FORMS}") from None


def _number(value: str, *, low: float, high: float | None = None) -> float:
    number = float(value)
    if not math.isfinite(number) or number < low or (high is not None and number > high):
        limit = f"between {low:g} and {high:g}" if high is not None else f"at least {low:g}"
        raise argparse.ArgumentTypeError(f"expected a finite number {limit}")
    return number


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive whole number")
    return number


def _probability(value: str) -> float:
    return _number(value, low=0, high=1)


def _nonnegative(value: str) -> float:
    return _number(value, low=0)


def _budget(args: argparse.Namespace):
    """--budget, else JEV_BUDGET, else five dollars: a runtime Budget."""
    from jevkit_runtime import Budget

    return Budget.from_settings(DEFAULT_BUDGET) if args.budget is None else Budget(args.budget)


def _margin(value: str) -> float:
    return _number(value, low=-1, high=1)


def _add_fields(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument("--on", action="append", required=required, metavar="COL[=COL]",
                        help="field to compare; repeat for more fields (city=town uses different names; "
                             "text= shows a field only the left records have, \"=place\" only the right; "
                             "quote a leading = because zsh expands it)")
    parser.add_argument("--left-id", metavar="COL",
                        help="unique left record ID; default: zero-based row number")
    parser.add_argument("--right-id", metavar="COL",
                        help="unique right record ID; default: zero-based row number")


def _add_question(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--entity", help="kind of record, for example firm, person or product; "
                                         "required unless --style rule")
    parser.add_argument("--define", dest="definition", default="", metavar="TEXT",
                        help="your match rule in plain English (default: no additional rule)")
    parser.add_argument("--style", choices=("identity", "rule"), default="identity",
                        help="identity asks whether both records are the same --entity; rule asks whether "
                             "the pair satisfies --define, which may state any relation (default: identity)")


def _add_clustering(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--linkage", choices=("average", "components"), default="average",
                        help="average: merge two clusters while the mean probability between them reaches "
                             "--threshold, so one wrong pair does not chain groups; components: join "
                             "everything reachable through pairs at or above it (default: average)")
    parser.add_argument("--unproposed", choices=("nonmatch", "ignore"), default="nonmatch",
                        help="under average linkage, a pair that blocking never proposed counts as a "
                             "non-match (p = 0), or is ignored so that only judged pairs vote; ignore keeps "
                             "thinly blocked groups whole but lets a lone wrong pair join two groups "
                             "(default: nonmatch)")


def _add_judging(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--budget", type=parse_budget, default=None, metavar="DOLLARS",
                        help="send no request that would take spending past this; each sets its estimated "
                             "price aside first (default: 5, or $JEV_BUDGET; none: no limit; 0: cached and "
                             "exact only)")
    parser.add_argument("--scores", metavar="FILE", help="save all candidate scores for a later audit")
    parser.add_argument("--report", metavar="FILE", help="save the report as Markdown")
    parser.add_argument("--save", metavar="DIR",
                        help="save the whole run in a folder, as Result.save() does: the links or clusters, "
                             "scores.csv and settings.json with full provenance. `review create`, "
                             "jlink.load and a replication package read this folder")
    parser.add_argument("--api", choices=tuple(PROVIDERS),
                        help="API provider (default: configured provider)")
    parser.add_argument("--model", metavar="ID", help="model identifier (default: provider's Jev model)")
    parser.add_argument("--no-cache", action="store_true", help="do not reuse or save cached judgments")
    parser.add_argument("--exact-shortcut", action="store_true",
                        help="accept equal nonempty normalized fields without judging; opt in only "
                             "when those fields establish identity (default: judge equal text too)")
    parser.add_argument("-j", type=_positive, default=32, dest="concurrency", metavar="N",
                        help="maximum simultaneous API requests (default: 32)")
    _add_per_call(parser)


def _add_per_call(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--per-call", type=_positive, default=None, metavar="N",
                        help="candidates of one left record judged together in a request; 1 judges every pair "
                             "alone (default: 20 for identity questions on a hosted Jev, otherwise 1)")


def _add_pair_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("left", metavar="LEFT", help="left .csv, .tsv, .dta or .parquet file")
    parser.add_argument("right", metavar="RIGHT", help="right .csv, .tsv, .dta or .parquet file")
    _add_fields(parser)
    _add_blocking(parser, "Default: 10 nearest text matches across all paired --on fields, "
                          "searched from each side (ngrams plus ngrams-reverse)")


def _add_blocking(parser: argparse.ArgumentParser, default: str) -> None:
    parser.add_argument("--block", action="append", metavar="RULE",
                        help="ngrams finds similar text, exact requires equal fields, initials finds "
                             "abbreviations, window keeps left minus right within a tolerance (1) or a "
                             "range (0..3), in weeks, days, hours, minutes or seconds with a w/d/h/m/s "
                             "suffix and as plain numbers without; within:COLS:RULE runs RULE inside "
                             f"groups equal on COLS; repeat to combine passes. Forms: {_BLOCK_FORMS}. "
                             + default)
    parser.add_argument("--date-format", metavar="FORMAT",
                        help="strptime format of text dates in window passes, such as %%m/%%d/%%Y; "
                             "LEFT=RIGHT gives each file its own and an empty side stays ISO 8601 "
                             "(default: ISO 8601, for example 2024-03-01 or 2024-03-01T14:30)")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2",
                        help="local SentenceTransformer for embeddings passes (optional install)")
    parser.add_argument("--embedding-revision", help="pin the embedding model to a Hub commit")
    parser.add_argument("--embedding-device", default="cpu", help="embedding device (default: cpu)")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="jlink", description="Link records across two datasets using a match rule in plain English.",
        epilog="Example: jev-link link firms.dta registry.dta --on name --entity firm -o links.csv\n"
               "On macOS /usr/bin/jlink is Java's tool. Use jev-link or python -m jlink instead.\n"
               "Tables: CSV, TSV, Stata (.dta), Parquet (requires pyarrow). Errors exit with status 2.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"jlink {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, title="commands")
    link = sub.add_parser(
        "link", help="choose links between two datasets",
        description="Propose similar pairs, judge your match rule, and choose links.",
        epilog='Example: jev-link link firms.dta registry.dta --on name --on city=town '
               '--entity firm --define "The same firm, despite abbreviations." --left-id gvkey '
               '--right-id id -o links.csv',
    )
    _add_pair_inputs(link)
    _add_question(link)
    link.add_argument("--how", choices=_HOW, default="one-to-one",
                      help="one-to-one: unique on both sides; many-to-one: one right per left; "
                           "one-to-many: one left per right; many-to-many: all qualifying pairs "
                           "(default: one-to-one)")
    link.add_argument("--threshold", type=_probability, default=0.5,
                      help="minimum match probability, 0 to 1 (default: 0.5)")
    link.add_argument("--min-margin", type=_margin, default=None,
                      help="keep a link only if its probability leads every competing pair by this much, "
                           "-1 to 1 (default: no such requirement)")
    link.add_argument("-o", "--output", metavar="FILE", help="links table; default: CSV on standard output")
    _add_judging(link)
    link.set_defaults(run=_link)
    resume = sub.add_parser(
        "resume", help="judge the pairs a saved run left unjudged or failed",
        description="Finish a run saved with --save: judge only its unjudged and failed pairs with the "
                    "saved question, fields and model, choose links again, and write the run back to "
                    "its folder. Blocking does not run again; the candidate pairs stay the saved ones. "
                    "Pairs the answer cache already holds cost nothing either way.",
        epilog="Example: jev-link resume run/ firms.dta registry.dta --budget 10",
    )
    resume.add_argument("run_dir", metavar="RUN", help="folder written by link --save")
    resume.add_argument("left", metavar="LEFT", help="the left table the run was made from")
    resume.add_argument("right", metavar="RIGHT", help="the right table the run was made from")
    resume.add_argument("--budget", type=parse_budget, default=None, metavar="DOLLARS",
                        help="send no request that would take this resume's spending past this "
                             "(default: 5, or $JEV_BUDGET; none: no limit)")
    resume.add_argument("--api", choices=tuple(PROVIDERS), help="API provider (default: the run's)")
    resume.add_argument("--model", metavar="ID", help="model identifier (default: the run's)")
    resume.add_argument("--no-cache", action="store_true", help="do not reuse or save cached judgments")
    resume.add_argument("-j", type=_positive, default=32, dest="concurrency", metavar="N",
                        help="maximum simultaneous API requests (default: 32)")
    resume.add_argument("-o", "--output", metavar="FILE", help="also write the links table here")
    resume.add_argument("--report", metavar="FILE", help="save the report as Markdown")
    resume.set_defaults(run=_resume)
    dedupe = sub.add_parser(
        "dedupe", help="group the records of one dataset that match each other",
        description="Link one dataset to itself: propose pairs of its records, judge each unordered pair "
                    "once, and group the records into clusters.",
        epilog='Example: jev-link dedupe firms.dta --on name --on city --entity firm --id gvkey '
               '--block ngrams:name:11 -o clusters.csv --scores scores.csv',
    )
    dedupe.add_argument("table", metavar="TABLE", help=".csv, .tsv, .dta or .parquet file to deduplicate")
    dedupe.add_argument("--on", action="append", required=True, metavar="COL",
                        help="field to compare; repeat for more fields")
    dedupe.add_argument("--id", metavar="COL", help="unique record ID; default: zero-based row number")
    _add_blocking(dedupe, "Default: 11 nearest text matches across all --on fields, because a record is "
                          "its own nearest match")
    _add_question(dedupe)
    dedupe.add_argument("--threshold", type=_probability, default=0.5,
                        help="probability that joins records, 0 to 1 (default: 0.5)")
    _add_clustering(dedupe)
    dedupe.add_argument("--estimate", action="store_true",
                        help="run blocking only; print the pair count and estimated cost without API calls")
    dedupe.add_argument("-o", "--output", metavar="FILE",
                        help="clusters table, one row per record; default: CSV on standard output")
    dedupe.add_argument("--links", metavar="FILE",
                        help="save the judged pairs that share a cluster, for `audit --links`")
    _add_judging(dedupe)
    dedupe.set_defaults(run=_dedupe)
    regroup = sub.add_parser(
        "cluster", help="group records again from saved dedupe scores, without API calls",
        description="Cluster saved dedupe scores under another threshold or linkage. No API calls.",
        epilog="Example: jev-link cluster scores.csv --records firms.dta --id gvkey --threshold 0.8 "
               "-o clusters.csv",
    )
    regroup.add_argument("scores", metavar="SCORES", help="scores table saved by dedupe --scores")
    regroup.add_argument("--records", metavar="TABLE",
                         help="the deduplicated dataset, so that records without any pair are listed too")
    regroup.add_argument("--id", metavar="COL", help="record ID in --records; default: zero-based row number")
    regroup.add_argument("--threshold", type=_probability, default=0.5,
                         help="probability that joins records, 0 to 1 (default: 0.5)")
    _add_clustering(regroup)
    regroup.add_argument("-o", "--output", metavar="FILE",
                         help="clusters table; default: CSV on standard output")
    regroup.add_argument("--links", metavar="FILE",
                         help="save the judged pairs that share a cluster, for `audit --links`")
    regroup.set_defaults(run=_cluster)
    estimate = sub.add_parser(
        "estimate", help="count candidates and estimate cost without API calls",
        description="Run blocking only; estimate judging cost and time without making API calls.",
        epilog="Example: jev-link estimate firms.dta registry.dta --on name --block ngrams:name:10",
    )
    _add_pair_inputs(estimate)
    _add_per_call(estimate)
    estimate.set_defaults(run=_estimate)
    audit = sub.add_parser(
        "audit", help="draw a sample of scored pairs for hand checking",
        description="Sample judged pairs across probability groups. Fill is_match with 1/0 or yes/no.",
        epilog="Example: jev-link audit scores.csv -n 200 --left firms.dta --right registry.dta "
               "--on name --left-id gvkey --right-id id -o audit.csv",
    )
    audit.add_argument("scores", metavar="SCORES", help="saved candidate scores table")
    audit.add_argument("--links", metavar="LINKS", help="actual final links table; adds selected membership")
    audit.add_argument("-n", type=_positive, default=200, help="number of pairs to sample (default: 200)")
    audit.add_argument("--left", metavar="LEFT", help="original left data, for side-by-side fields")
    audit.add_argument("--right", metavar="RIGHT", help="original right data, for side-by-side fields")
    _add_fields(audit, required=False)
    audit.add_argument("-o", "--output", required=True, metavar="FILE", help="table to label by hand")
    audit.set_defaults(run=_audit)
    evaluate = sub.add_parser(
        "evaluate", help="report accuracy from the hand-labeled audit",
        description="Evaluate thresholded pair scores or saved final-link membership from a labeled audit. "
                    "Recall covers judged candidates only; Brier and calibration always assess pair scores.",
        epilog="Example: jev-link evaluate labeled_firms.dta --threshold 0.8 --markdown",
    )
    evaluate.add_argument("labeled", metavar="LABELED", help="audit table with completed is_match labels")
    evaluate.add_argument("--mode", choices=("threshold", "selected"), default="threshold",
                          help="threshold assesses pair scores (default); "
                               "selected assesses saved final links")
    evaluate.add_argument("--threshold", type=_probability, default=0.5,
                          help="pair probability cutoff, used only in threshold mode (default: 0.5)")
    evaluate.add_argument("--markdown", action="store_true",
                          help="print a Markdown table for a data appendix")
    evaluate.set_defaults(run=_evaluate)
    from .review_cli import add_parser as add_review_parser

    add_review_parser(sub)
    return parser


def _fields(args: argparse.Namespace, left: pd.DataFrame, right: pd.DataFrame) -> list:
    on = [_column(item, unpaired=True) for item in args.on]
    for _, a, b in parse_on(on, unpaired=True):
        check_columns(left, [a] if a is not None else [], args.left)
        check_columns(right, [b] if b is not None else [], args.right)
    ids(left, args.left_id, args.left)
    ids(right, args.right_id, args.right)
    return on


def _inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, list, list | None]:
    # Parse rules before importing the independently developed blocking module.
    specs = [_block_spec(rule) for rule in args.block or []]
    left, right = read_table(args.left), read_table(args.right)
    on = _fields(args, left, right)
    return left, right, on, _blockers(args, specs, left, right, args.left, args.right)


def _blockers(args: argparse.Namespace, specs: list, left: pd.DataFrame, right: pd.DataFrame,
              left_name: str, right_name: str) -> list | None:
    blockers = None
    if specs:
        from . import block

        def build(spec):
            kind, columns, options = spec
            for _, a, b in parse_on(columns):
                check_columns(left, [a], left_name)
                check_columns(right, [b], right_name)
            kwargs = dict(options)
            if kind == "within":
                return block.within(build(kwargs.pop("child")), *columns)
            if kind == "embeddings":
                kwargs.update(model=args.embedding_model, revision=args.embedding_revision,
                              device=args.embedding_device)
            if kind == "window" and kwargs["unit"] is not None:
                kwargs["date_format"] = _date_formats(args.date_format)
            return getattr(block, kind)(*columns, **kwargs)

        blockers = [build(spec) for spec in specs]
    return blockers


def _date_formats(value: str | None) -> tuple[str | None, str | None] | None:
    """FORMAT for both files, or LEFT=RIGHT, where an empty side keeps ISO 8601."""
    if value is None:
        return None
    parts = value.split("=")
    if len(parts) > 2 or not value.strip("= "):
        raise ValueError(f"--date-format {value!r}: use FORMAT, or LEFT_FORMAT=RIGHT_FORMAT with an "
                         "empty side for ISO 8601")
    left, right = (parts[0], parts[-1])
    return (left.strip() or None, right.strip() or None)


def _outputs(inputs: list[str], tables: list[str | None], report: str | None = None,
             run: tuple[str | None, str] = (None, "")) -> None:
    """Refuse outputs that are malformed or would replace an input or another output, before any work.

    `run` is (--save directory, the name of its links or clusters file).
    """
    seen = {Path(path).expanduser().resolve() for path in inputs}
    for value in [*tables, report]:
        if value is None:
            continue
        path = Path(value).expanduser()
        if value in tables and path.suffix.lower() not in FORMATS:
            raise ValueError(f"{value!r}: expected a .csv, .tsv, .dta or .parquet output file")
        if path.resolve() in seen:
            raise ValueError(f"{value!r}: choose a separate output file; it repeats an input or output path")
        if not path.parent.is_dir() or path.is_dir():
            raise ValueError(f"{value!r}: output needs an existing folder and a file name")
        if path.suffix.lower() == ".parquet" and value in tables:
            from .io import _require_arrow

            _require_arrow(path)
        seen.add(path.resolve())
    directory, first = run
    if directory is not None:
        folder = Path(directory).expanduser()
        if folder.resolve() in seen:
            raise ValueError(f"--save {directory!r}: choose a separate folder; it repeats an input or output path")
        if (not directory.strip() or ((folder.exists() or folder.is_symlink()) and not folder.is_dir())
                or not folder.resolve().parent.is_dir()):
            raise ValueError(f"--save {directory!r}: name a new or existing folder inside an existing one")
        for name in (first, "scores.csv", "settings.json"):
            member = folder / name
            if member.resolve() in seen:
                raise ValueError(f"--save {directory!r}: its {name} would replace an input or another output; "
                                 "choose a separate folder")
            if (member.exists() or member.is_symlink()) and not member.is_file():
                raise ValueError(f"--save {directory!r}: its {name} must be a file, not a directory or special file")


def _link(args: argparse.Namespace) -> None:
    _outputs([args.left, args.right], [args.output, args.scores], args.report, (args.save, "links.csv"))
    _question(args)
    left, right, on, blockers = _inputs(args)
    from .linker import Linker

    linker = Linker(entity=args.entity, definition=args.definition, on=on, blockers=blockers,
                    style=args.style, api=args.api, model=args.model, cache=not args.no_cache,
                    concurrency=args.concurrency, exact_shortcut=args.exact_shortcut, per_call=args.per_call)
    result = linker.link(left, right, left_id=args.left_id, right_id=args.right_id, how=args.how,
                         threshold=args.threshold, min_margin=args.min_margin, budget=_budget(args),
                         progress=sys.stderr.isatty())  # no progress bar in Stata logs, R output or pipes
    if args.output:
        write_table(result.links, args.output)
    else:
        result.links.to_csv(sys.stdout, index=False)
    if args.scores:
        write_table(result.scores, args.scores)
    if args.report:
        Path(args.report).expanduser().write_text(result.report(), encoding="utf-8")
    if args.save:
        result.save(Path(args.save).expanduser())
    print(f"jlink: {len(left):,} left records, {len(right):,} right records; "
          f"{len(result.candidates):,} candidate pairs; {len(result.links):,} links; "
          f"{result.meter.calls:,} calls; ${result.meter.cost:.4f}", file=sys.stderr)


def _resume(args: argparse.Namespace) -> None:
    _outputs([args.left, args.right], [args.output], args.report, (args.run_dir, "links.csv"))
    from .linker import Result, load

    folder = Path(args.run_dir).expanduser()
    result = load(folder)
    if not isinstance(result, Result):
        raise ValueError(f"{args.run_dir!r} holds a dedupe run; resume finishes two-table link runs")
    left, right = read_table(args.left), read_table(args.right)
    before = result.meter.calls
    result = result.resume(left, right, budget=_budget(args), api=args.api, model=args.model,
                           concurrency=args.concurrency, cache=not args.no_cache, progress=sys.stderr.isatty())
    result.save(folder)
    if args.output:
        write_table(result.links, args.output)
    if args.report:
        Path(args.report).expanduser().write_text(result.report(), encoding="utf-8")
    left_over = int(result.scores["source"].isin(["unjudged", "error"]).sum())
    print(f"jlink: {len(result.links):,} links; {result.meter.calls - before:,} new calls; "
          f"{left_over:,} pairs still unjudged or failed; saved to {folder}", file=sys.stderr)


def _estimate(args: argparse.Namespace) -> None:
    left, right, on, blockers = _inputs(args)
    from .block import candidates

    pairs = candidates(left, right, on=on, blockers=blockers, left_id=args.left_id, right_id=args.right_id)
    _print_estimate(pairs, f"{len(left):,} left records; {len(right):,} right records",
                    _pair_price(pairs, left, right, on, args.left_id, args.right_id, args))


def _pair_price(pairs, left, right, on, left_id, right_id, args) -> tuple[float, int, int, float]:
    """Tokens per pair by the runtime's estimate, requests, pairs per request at most, and the list price."""
    from jevkit_runtime import resolve as resolve_backend

    from .judge import pair_tokens, resolve_per_call

    backend = resolve_backend(PROVIDERS, getattr(args, "api", None), model=getattr(args, "model", None),
                              require_key=False)
    style = getattr(args, "style", "identity")
    per_call = resolve_per_call(args.per_call, backend, style)
    tokens, requests = pair_tokens(
        pairs, left, right, on=on, entity=getattr(args, "entity", None) or "record",
        definition=getattr(args, "definition", "") or "", style=style, left_id=left_id, right_id=right_id,
        model=backend.model, per_call=per_call)
    return tokens or 0.0, requests, per_call, backend.price_per_mtok


def _print_estimate(pairs: pd.DataFrame, sizes: str, price: tuple[float, int, int, float]) -> None:
    from .judge import REQUESTS_PER_SECOND

    n = len(pairs)
    tokens, requests, per_call, per_million = price
    for item in pairs.attrs.get("blocking", {}).get("passes", []):
        lost = item.get("dropped_values")
        counts = lost and {side: lost[side]["missing"] + lost[side]["unparseable"]
                           for side in ("left", "right")}
        if counts and any(counts.values()):
            print(f"{item['name']}: {counts['left']:,} left and {counts['right']:,} right records have a "
                  f"missing or unreadable value and cannot pair in this pass")
    print(f"{sizes}; {n:,} candidate pairs\n"
          f"Judging cost scenario: ${n * tokens * per_million / 1_000_000:.6f}\n"
          f"Judging time scenario: {requests / REQUESTS_PER_SECOND:.1f} seconds\n"
          f"Assumes {tokens:,.0f} input tokens per pair (the runtime's estimate over a sample of these "
          f"records) at ${per_million:g} per million, and {requests:,} requests of up to {per_call} "
          f"candidate{'s' if per_call > 1 else ''} at {REQUESTS_PER_SECOND} a second (short records). "
          "Actual cost and time depend on caching, exact matches and the provider. No API calls.")


def _question(args: argparse.Namespace) -> None:
    if args.style == "rule" and not args.definition.strip():
        raise ValueError("--style rule asks whether a pair satisfies --define, so --define cannot be empty")
    if args.style == "identity" and not (args.entity or "").strip():
        raise ValueError("--entity must name a kind of record, such as firm (only --style rule can omit it)")


def _dedupe(args: argparse.Namespace) -> None:
    tables = [] if args.estimate else [args.output, args.scores, args.links]
    _outputs([args.table], tables, None if args.estimate else args.report,
             (None if args.estimate else args.save, "clusters.csv"))
    if not args.estimate:
        _question(args)
    specs = [_block_spec(rule) for rule in args.block or []]
    frame = read_table(args.table)
    on = [_column(item) for item in args.on]
    for _, a, b in parse_on(on):
        check_columns(frame, [a, b], args.table)
    ids(frame, args.id, args.table)
    blockers = _blockers(args, specs, frame, frame, args.table, args.table)
    if args.estimate:
        from .block import self_candidates

        pairs = self_candidates(frame, on=on, blockers=blockers, id=args.id)
        return _print_estimate(pairs, f"{len(frame):,} records, paired with each other",
                               _pair_price(pairs, frame, frame, on, args.id, args.id, args))
    from .linker import Linker

    linker = Linker(entity=args.entity, definition=args.definition, on=on, blockers=blockers,
                    style=args.style, api=args.api, model=args.model, cache=not args.no_cache,
                    concurrency=args.concurrency, exact_shortcut=args.exact_shortcut, per_call=args.per_call)
    result = linker.dedupe(frame, id=args.id, threshold=args.threshold, linkage=args.linkage,
                           unproposed=args.unproposed, budget=_budget(args), progress=sys.stderr.isatty())
    _write_clusters(result.clusters, result.links, args)
    if args.scores:
        write_table(result.scores, args.scores)
    if args.report:
        Path(args.report).expanduser().write_text(result.report(), encoding="utf-8")
    if args.save:
        result.save(Path(args.save).expanduser())
    print(f"jlink: {len(frame):,} records; {len(result.candidates):,} candidate pairs; "
          f"{_grouped(result.clusters)}; {result.meter.calls:,} calls; ${result.meter.cost:.4f}",
          file=sys.stderr)


def _grouped(clusters: pd.DataFrame) -> str:
    sizes = clusters.drop_duplicates("cluster_id")["cluster_size"]
    return (f"{int((sizes > 1).sum()):,} clusters of two or more records, "
            f"holding {int(sizes[sizes > 1].sum()):,}")


def _write_clusters(clusters: pd.DataFrame, links: pd.DataFrame, args: argparse.Namespace) -> None:
    if args.output:
        write_table(clusters, args.output)
    else:
        clusters.to_csv(sys.stdout, index=False)
    if args.links:
        write_table(links, args.links)


def _cluster(args: argparse.Namespace) -> None:
    _outputs([args.scores] + ([args.records] if args.records else []), [args.output, args.links])
    if args.id and not args.records:
        raise ValueError("--id names a column of --records; give both, or neither")
    scores = read_table(args.scores)
    check_columns(scores, ["left_id", "right_id"], args.scores)
    _numeric(scores, ["p"], args.scores, round_trip=True)
    record_ids = None
    if args.records:
        records = read_table(args.records)
        _align_ids(scores, records, args.id, "left", key="left_id")
        _align_ids(scores, records, args.id, "right", key="right_id")
        record_ids = ids(records, args.id, args.records)
    from .cluster import cluster
    from .linker import DedupeResult

    clusters = cluster(scores, ids=record_ids, threshold=args.threshold, linkage=args.linkage,
                       unproposed=args.unproposed)
    _write_clusters(clusters, DedupeResult(clusters, scores, {}).links, args)
    print(f"jlink: {len(clusters):,} records; {_grouped(clusters)}; {args.linkage} linkage at "
          f"{args.threshold:g}; no API calls", file=sys.stderr)


def _numeric(frame: pd.DataFrame, columns: list[str], path: str, *, every_row: str = "",
             round_trip: bool = False) -> None:
    """Parse numeric columns. `every_row` says how to recover a column that may have no empty cells."""
    check_columns(frame, columns, path)
    for column in columns:
        try:
            # Saved clustering scores must retain every bit: exact means can lie on a threshold.
            frame[column] = (frame[column].astype(float) if round_trip
                             else pd.to_numeric(frame[column], errors="raise"))
        except (ValueError, TypeError):
            allowed = f"a number in every row; {every_row}" if every_row else "numbers or empty cells"
            raise ValueError(f"{path!r}: column {column!r} must contain {allowed}") from None


def _align_ids(scores: pd.DataFrame, frame: pd.DataFrame, column: str | None, side: str,
               key: str | None = None) -> None:
    values = ids(frame, column, side)
    # CSV scores contain text even when the original Stata IDs were numeric.
    # Translate through the source IDs, without guessing numeric types for text IDs.
    mapping = {str(value): value for value in values}
    if len(mapping) != len(values):
        raise ValueError(f"{side!r}: IDs must also be unique when written as text")
    key = key or f"{side}_id"
    converted = scores[key].map(lambda value: mapping.get(str(value), value))
    if not converted.isin(values).all():
        raise ValueError(f"scores column {key!r} contains an ID absent from the original {side} data")
    scores[key] = converted


def _audit(args: argparse.Namespace) -> None:
    enrich = any((args.left, args.right, args.on, args.left_id, args.right_id))
    if enrich and not all((args.left, args.right, args.on)):
        raise ValueError("audit needs --left, --right and --on together to show record fields")
    _outputs([args.scores] + ([args.links] if args.links else [])
             + ([args.left, args.right] if enrich else []), [args.output])
    scores = read_table(args.scores)
    check_columns(scores, ["left_id", "right_id"], args.scores)
    _numeric(scores, ["p"], args.scores)
    links = read_table(args.links) if args.links else None
    if links is not None:
        check_columns(links, ["left_id", "right_id"], args.links)
    kwargs = {}
    if enrich:
        left, right = read_table(args.left), read_table(args.right)
        on = _fields(args, left, right)
        _align_ids(scores, left, args.left_id, "left")
        _align_ids(scores, right, args.right_id, "right")
        if links is not None:
            _align_ids(links, left, args.left_id, "left")
            _align_ids(links, right, args.right_id, "right")
        kwargs = dict(left=left, right=right, on=on, left_id=args.left_id, right_id=args.right_id)
    if links is not None:
        kwargs["links"] = links
    from .audit import audit_sample

    write_table(audit_sample(scores, n=args.n, **kwargs), args.output)


def _evaluate(args: argparse.Namespace) -> None:
    labeled = read_table(args.labeled)
    check_columns(labeled, ["is_match", "bin", "p"], args.labeled)
    # Stata stores the bins as coded value labels. Naming them is a one-to-one relabeling: the
    # strata, their order and every number stay as they are, and the report reads "(0.2, 0.5]", not "2".
    names = stata_value_labels(args.labeled, "bin")
    if len(set(names.values())) == len(names) and labeled["bin"].isin(names).all():
        labeled["bin"] = labeled["bin"].map(names)
    from .audit import _blank, evaluate

    # As in the Python API, a row without a label need not have a usable probability.
    labeled["p"] = labeled["p"].mask(_blank(labeled["is_match"]))
    _numeric(labeled, ["p"], args.labeled)
    _numeric(labeled, ["weight"], args.labeled,
             every_row="rows with a blank label need theirs too, so restore it from the table `audit` wrote")
    result = evaluate(labeled, threshold=args.threshold, mode=args.mode)
    print(result.to_markdown() if args.markdown else result.summary())


def cli(argv: list[str] | None = None) -> None:
    """Run a command, keeping expected failures short and suitable for shell scripts."""
    try:
        args = _parser().parse_args(argv)
        with warnings.catch_warnings():
            # Keep name-repair and resolver warnings off CSV standard output.
            warnings.showwarning = lambda message, *a, **kw: print(
                "jlink: warning: " + " ".join(str(message).split()), file=sys.stderr
            )
            args.run(args)
    except (Exception, KeyboardInterrupt) as exc:
        message = "interrupted" if isinstance(exc, KeyboardInterrupt) else str(exc)
        print("jlink: " + (" ".join(message.split()) or type(exc).__name__), file=sys.stderr)
        raise SystemExit(2) from None
