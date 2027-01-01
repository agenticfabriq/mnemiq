"""The `mnemiq` command: enrich, build, ask, serve, eval, extensions."""

from __future__ import annotations

import argparse
import logging
import sys

from mnemiq.adapters import place
from mnemiq.agent.modes import MODES
from mnemiq.config import ManifestError, Settings
from mnemiq.contract.seams import disclosure_sentence
from mnemiq.contract import IdentityContext
from mnemiq.profiles import UnknownProfile
from mnemiq.runtime import SnapshotMissing, build_runtime

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mnemiq", description="Open-source data-agent engine.")
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("enrich", help="profile + describe the source; save a snapshot")
    e.add_argument("--add", action="store_true",
                   help="enrich the manifest's tables and keep every other table the latest snapshot holds, reading the "
                        "joins between them again; needs an earlier snapshot of the source")
    e.add_argument("--for-superset", action="store_true",
                   help="enrich an Oracle source over this direct connection for a server in Superset mode, recording "
                        "the service and schema the connection reads, which that server checks before it serves the "
                        "snapshot (on PostgreSQL, Superset mode is enriched through Superset instead)")
    e.add_argument("--finish", metavar="FILE", default=None,
                   help="save a run that could not be saved, from the file it was kept in; nothing is read or asked again")
    sub.add_parser("build", help="index the current snapshot for retrieval")
    sub.add_parser(
        "refresh", help="re-crawl the source; re-enrich + publish if the catalog changed"
    )

    a = sub.add_parser("ask", help="ask a question in natural language")
    a.add_argument("question")
    a.add_argument("--json", action="store_true", help="emit the machine record")
    a.add_argument("--principal", default=None, help="identity principal (defaults to MNEMIQ_PRINCIPAL)")
    a.add_argument("--roles", default=None, help="comma-separated (defaults to MNEMIQ_ROLES)")
    a.add_argument("--mode", choices=sorted(MODES), default=None,
                   help="instant (cheapest) | thinking (default) | deep (highest precision)")
    a.add_argument("--profile", default=None, help="a profile this deployment offers you (defaults to its default)")

    c = sub.add_parser("check-search", help="for each question, does table search find the tables its gold SQL "
                                            "reads, and does the prompt fit the window? (no model call)")
    c.add_argument("--questions", required=True, help="a JSON list of {id, question, gold_sql}")
    c.add_argument("--names", action="store_true", help="also print the gold tables' names (off: counts and ids only)")
    c.add_argument("--out", default=None, help="write the report to this file, apart from the deployment's own "
                                               "warnings on the terminal, which can name tables: send this file")
    c.add_argument("--principal", default=None, help="identity principal (defaults to MNEMIQ_PRINCIPAL)")
    c.add_argument("--roles", default=None, help="comma-separated (defaults to MNEMIQ_ROLES)")
    w = sub.add_parser("write", help="execute a single INSERT/UPDATE/DELETE (governed)")
    w.add_argument("sql")
    w.add_argument("--json", action="store_true",
                   help="emit the result as MCP db_write does (the statement as asked, never as executed)")
    w.add_argument("--principal", default=None, help="identity principal (defaults to MNEMIQ_PRINCIPAL)")
    w.add_argument("--roles", default=None, help="comma-separated (defaults to MNEMIQ_ROLES)")

    f = sub.add_parser("feedback", help="keep the right SQL for a question the engine got wrong or declined, once it "
                                        "passes the engine's checks, for a person to approve")
    f.add_argument("--question", required=True, help="the question, as it was asked")
    f.add_argument("--sql", required=True, help="the SELECT that answers it; it is checked, then run")
    f.add_argument("--note", default=None, help="anything the person approving it should know")
    f.add_argument("--by", default=None, help="who is giving it (defaults to MNEMIQ_PRINCIPAL)")
    f.add_argument("--golden", default=None, help="the file its eval case is added to, a question file for "
                                                  "`mnemiq sweep` (default: eval-cases.json beside the corrections)")

    k = sub.add_parser("corrections", help="list, approve, retire or apply what `mnemiq feedback` kept")
    ks = k.add_subparsers(dest="corrections_command", required=True)
    kl = ks.add_parser("list", help="every correction: its state, who gave and who approved it")
    kl.add_argument("--check", action="store_true", help="also check each against the source again")
    ka = ks.add_parser("approve", help="check a correction again and approve it")
    ka.add_argument("--yes", action="store_true", help="approve one that may name a person: it reads a personal "
                                                             "column and holds a written value")
    kr = ks.add_parser("retire", help="take a correction back; it stays in the file, retired")
    ks.add_parser("apply", help="lay the approved corrections in the latest snapshot, take out what is no longer approved, "
                                "and make its index; calls no model but the embedder")
    for one in (ka, kr):
        one.add_argument("id", help="the correction's id, as `mnemiq corrections list` gives it")
    ka.add_argument("--by", default=None, help="who is approving it (defaults to MNEMIQ_PRINCIPAL)")

    c = sub.add_parser("config", help="print a .env.example template (all knobs, defaults, docs)")
    c.add_argument("action", nargs="?", choices=["example"], default="example")
    d = sub.add_parser("digest-ontology", help="TTL/SKOS/OWL -> ontology records JSON")
    d.add_argument("--ttl", action="append", required=True,
                   help="a .ttl file or a directory of them; repeatable")
    d.add_argument("--out", required=True, help="output records JSON path")
    d.add_argument("--public", action="store_true",
                   help="mark these definitions as a public standard (visible to every identity); "
                        "omit for a confidential taxonomy, which stays hidden unless bound+granted")

    s = sub.add_parser("serve", help="run the MCP server on stdio, or the HTTP API with --http")
    s.add_argument("--http", action="store_true", help="serve the HTTP API (needs mnemiq[server])")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    sub.add_parser("metrics", help="print observability SLOs from the answer log")

    _add_sweep(sub)

    e = sub.add_parser("eval", help="run the ACME golden set")
    e.add_argument("--golden", default="evals/acme.json")
    e.add_argument("--gate", action="store_true", help="exit non-zero on accuracy regression")
    e.add_argument("--record", action="store_true", help="record this run in the accuracy trend")

    x = sub.add_parser("extensions", help="pre-seed DuckDB's extensions for a MNEMIQ_LOCAL_ONLY machine")
    xs = x.add_subparsers(dest="extensions_command", required=True)
    xf = xs.add_parser(
        "fetch", help="download the extensions, on a connected machine, into a directory to copy to "
                      "a local-only one")
    xf.add_argument("--out", required=True, help="the directory to download into")
    xf.add_argument("--platform", default=None,
                    help="the local-only machine's DuckDB platform, e.g. linux_amd64 (default: "
                         "this machine's); its refusal names it")
    xf.add_argument("names", nargs="*",
                    help="the extensions to fetch (default: all mnemiq loads -- fts, "
                         "postgres, sqlite)")
    return p


def _add_sweep(sub) -> None:
    """`mnemiq sweep`, whose actions each read one sweep's config file, which docs/sweeps.md explains."""
    from mnemiq.sweep.arms import ROUNDS

    s = sub.add_parser(
        "sweep", help="measure settings on your questions and propose a profile for each model",
        description="Measure settings on a question set with known answers, and propose a settings profile for "
                    "each model, with its evidence, for a person to promote. See docs/sweeps.md.")
    actions = s.add_subparsers(dest="sweep_command", required=True)
    helps = {
        "plan": "say what the sweep will run, what it will cost, and the smallest gain it could show; runs nothing",
        "run": "run the sweep's rounds, resuming where an earlier run stopped",
        "report": "print each round's table: every arm against the start, question by question",
        "propose": "apply the config's rule to the finished sweep and write each model's profile and evidence",
        "starter": "write a starter profile and its evidence from finished sweeps that found it safe over the engine's "
                   "defaults",
        "publish-screen": "write a search's screen, each value it tried against the engine's defaults, as the build's "
                          "screen evidence beside the starters, which the guide shows",
    }
    epilogs = {"run": "Exit status: 0 once the rounds asked for have run; 3 when the budget stopped the sweep before "
                      "an arm it could not cover (raise the budget in [search] and run again: it resumes); 1 for a "
                      "refusal, an endpoint that stopped answering or a worker that died.",
               "starter": "The starter is written into the engine's own starters folder, so run it from a checkout at "
                          "the sweeps' commit. See docs/starters.md."}
    parsers = {}
    for name, text in helps.items():
        parsers[name] = actions.add_parser(name, help=text, description=text[:1].upper() + text[1:] + ".",
                                           epilog=epilogs.get(name))
        parsers[name].add_argument("--config", required=True, help="the sweep's config file (TOML)")
    # The one action whose config is optional: with none, the page teaches from the reference and the starters alone.
    guide = actions.add_parser(
        "guide", help="write a page that teaches the settings, shows what was measured, and writes a sweep config to "
                      "try them; runs nothing",
        description="Write one self-contained HTML page: each setting by technique, what the shipped starters and, "
                    "with --config, a finished sweep measured, and a planner that writes a sweep config. Runs nothing "
                    "and calls no model.",
        epilog="Exit status: 0 once the page is written (its path is printed); 1 for a sweep the report refuses or a "
               "page that cannot be written. See docs/sweeps.md.")
    guide.add_argument("--out", required=True, metavar="PATH", help="the page to write (HTML)")
    guide.add_argument("--config", help="a sweep's config file (TOML), to show its screen's results")
    guide.add_argument("--dataset", metavar="LABEL", help="what the page calls that sweep's questions")
    parsers["run"].add_argument("--until", choices=ROUNDS, metavar="ROUND",
                                help="stop after this round: one the strategy runs, of " + ", ".join(ROUNDS))
    parsers["run"].add_argument("--smoke", type=int, metavar="N",
                                help="instead, run each arm of the first round once on its first N questions to "
                                     "tune on, in <out>/smoke, which nothing else reads")
    parsers["report"].add_argument("--round", choices=ROUNDS, metavar="ROUND",
                                   help="report this round only (default: every round that has run), of "
                                        + ", ".join(ROUNDS))
    parsers["propose"].add_argument(
        "--choose", metavar="ARM",
        help="a person's pick in place of the rule's: an arm's label as the report shows it, or start (or "
             "defaults, in check mode). It applies to every model, and must name an arm that ran and is valid in "
             "every run")
    parsers["starter"].add_argument("--model", required=True,
                                    help="the model in [models] whose build the starter is for")
    parsers["starter"].add_argument("--dataset", required=True, metavar="NAME",
                                    help="the question set's label, as the starter's description and evidence give "
                                         "it: 1 to 80 printable ASCII characters, with no / or \\")
    parsers["starter"].add_argument("--name",
                                    help="the starter's name, which must be the build's: the part of "
                                         "[models.<model>.build] model after the /, lowercased (the default)")
    parsers["publish-screen"].add_argument("--model", required=True,
                                           help="the model in [models] whose build the screen evidence is for")
    parsers["publish-screen"].add_argument("--dataset", required=True, metavar="NAME",
                                           help="the question set's label, as the evidence gives it: 1 to 80 printable "
                                                "ASCII characters, with no / or \\")
    parsers["starter"].add_argument("--search", metavar="CONFIG",
                                    help="the config file of the search whose proposal the check started from, whose "
                                         "evidence joins the starter's")


# `mnemiq sweep run`'s exit status when the budget stopped the sweep: neither finished (0) nor failed (1).
SWEEP_BUDGET_STOP = 3


def _cmd_sweep(args) -> int:
    """One action of `mnemiq sweep`. A refusal (`SweepConfigError`) is printed and exits 1 with no traceback, and so
    does a run that stopped because an endpoint stopped answering or a worker died. A run the budget stopped exits
    `SWEEP_BUDGET_STOP`."""
    from mnemiq.sweep.config import SweepConfigError, load_config

    try:
        if args.sweep_command == "guide":
            return _sweep_guide(args)
        cfg = load_config(args.config)
        if args.sweep_command == "plan":
            from mnemiq.sweep.plan import measured_tokens, render

            print(render(cfg, tokens=measured_tokens(cfg)), end="")
        elif args.sweep_command == "run":
            return _sweep_run(cfg, args)
        elif args.sweep_command == "report":
            _sweep_report(cfg, args)
        elif args.sweep_command == "propose":
            _sweep_propose(cfg, args)
        elif args.sweep_command == "starter":
            _sweep_starter(cfg, args)
        elif args.sweep_command == "publish-screen":
            from mnemiq.sweep.screen_evidence import publish_screen

            print(publish_screen(cfg, args.model, args.dataset))
    except SweepConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _sweep_guide(args) -> int:
    """The guide page, written to `--out`. A sweep it is given is read as `report` reads it, so a sweep run under
    another config is refused (`SweepConfigError`, which the caller prints)."""
    from pathlib import Path

    from mnemiq.sweep.config import load_config
    from mnemiq.sweep.guide import guide_data
    from mnemiq.sweep.guide_page import render_guide

    if args.dataset is not None and args.config is None:
        print("--dataset names a sweep's questions, so it needs --config", file=sys.stderr)
        return 1
    page = render_guide(guide_data(load_config(args.config) if args.config else None, args.dataset))
    try:
        Path(args.out).write_text(page, encoding="utf-8")
    except OSError as exc:
        print(f"cannot write {args.out}: {exc.strerror}", file=sys.stderr)
        return 1
    print(args.out)
    return 0


def _sweep_run(cfg, args) -> int:
    from mnemiq.sweep.config import sweep_record
    from mnemiq.sweep.run import run

    try:
        run(cfg, until=args.until, smoke=args.smoke)
    except SystemExit as exc:  # an endpoint stopped answering, or a worker died: `run` says which, and what to do
        if not isinstance(exc.code, str):
            return exc.code or 0
        print(exc.code, file=sys.stderr)
        return 1
    state = sweep_record(cfg)
    if args.smoke is not None:
        print(f"The smoke ran each arm of the first round on its first {args.smoke} questions to tune on, in "
              f"{cfg.sweep.out}/smoke, which nothing else reads.")
    elif state.get("stopped") == "budget":
        print("The budget stopped the sweep before an arm it could not cover, as said above. Raise budget_hours or "
              "budget_dollars in [search] and run again: a larger budget resumes the sweep where it stopped.")
        return SWEEP_BUDGET_STOP
    elif state.get("finished"):
        print("The sweep has finished its rounds. `mnemiq sweep report` shows them, and `mnemiq sweep propose` "
              "proposes a profile for each model.")
    elif args.until is not None:
        print(f"The sweep ran through the {args.until} round. Run it again without --until to go on: it resumes "
              "where it stopped.")
    return 0


def _sweep_report(cfg, args) -> None:
    """The round asked for, or every round the strategy runs that has run an arm of its own: a grid that follows a
    screen shows the screen's start, and with nothing kept to combine that is all it would show."""
    from mnemiq.sweep.plan import rounds_of
    from mnemiq.sweep.report import graded_controls, report, report_repeats

    rounds = [args.round] if args.round else list(rounds_of(cfg.search.strategy))
    repeats, note = report_repeats(cfg)
    if note is not None:
        print(f"{note}\n")
    controls = graded_controls(cfg)   # once, for every round
    tables = []
    for round in rounds:
        text, records = report(cfg, round, repeats=repeats, controls=controls)
        if text and (args.round or any(r["round"] == round and r["control"] is None for r in records)):
            tables.append(text)
    if tables:
        print("\n".join(tables), end="")
    else:
        where = f"the {args.round} round" if args.round else "any round"
        print(f"Nothing has run in {where} of this sweep yet.")


def _sweep_propose(cfg, args) -> None:
    from mnemiq.sweep.propose import propose

    for model, result in propose(cfg, args.choose).items():
        by = "a person" if result["chosen_by"] == "person" else "the rule"
        print(f"{model}: {result['chosen'] or 'nothing'} (chosen by {by})")
        print(f"  {result['why']}")
        print(f"  profile: {result['profiles_file'] or 'none written'}")
        print(f"  evidence: {result['evidence_file']}")


def _sweep_starter(cfg, args) -> None:
    from mnemiq.sweep.config import load_config
    from mnemiq.sweep.starters import publish_starter

    search = load_config(args.search) if args.search else None
    written = publish_starter(cfg, args.model, args.dataset, name=args.name, search=search)
    for label, path in zip(("starter", "evidence"), written, strict=True):
        print(f"{label}: {path}")


def _identity(args, settings: Settings | None = None) -> IdentityContext:
    # The CLI built its own IdentityContext instead of reusing `identity_from_settings`, so every
    # field it hardcoded drifted: `--roles` defaulted to `""`, `--principal` to `"local"`, and
    # `tenant_id` was unconditionally `"local"`. MCP and `/v1` both called `identity_from_settings`
    # and honoured the env vars; the CLI was the only surface that ignored them. The failure was
    # invisible: an empty role set grants nothing, and the engine's refusal is accurate, so a
    # first-time user with MNEMIQ_ROLES=analyst in their .env reads a working engine as broken.
    #
    # Delegating to `identity_from_settings` for the base removes the drift at the root. The CLI
    # flags override when explicitly passed (`default=None` distinguishes "the user said nothing"
    # from "the user passed a value"), which matches how the rest of the configuration resolves.
    from mnemiq.config import identity_from_settings

    # THE TWO FLAGS FALL BACK BY DIFFERENT RULES, deliberately, because empty means something
    # different for each. `--roles ""` is a real instruction -- grant nothing -- so it is honoured
    # over the environment and only an ABSENT flag falls through. An empty principal is not an
    # instruction, so a blank one falls through as if unset rather than building an identity with
    # no principal at all.
    base = identity_from_settings(settings)
    roles_raw = getattr(args, "roles", None)
    return IdentityContext(
        tenant_id=base.tenant_id,
        principal_id=(getattr(args, "principal", None) or "").strip() or base.principal_id,
        # Stripped for the same reason `identity_from_settings` strips: `--roles "analyst, viewer"`
        # is what a person types, and an unstripped " viewer" matches no policy role, grants
        # nothing, and reads as the engine being broken.
        roles=([r.strip() for r in roles_raw.split(",") if r.strip()]
               if roles_raw is not None else base.roles),
    )


# What a command loads beyond the deployment's sources, for the local-only boot check. `eval` reads
# the ACME golden set through `DuckDBPostgresAdapter(settings.pg_dsn)` whatever the manifest says,
# so a SQLite deployment passed the check and `eval` then refused (Codex's review of M107).
_COMMAND_EXTENSIONS = {"eval": ("postgres",)}


def _cmd_extensions(settings: Settings, args) -> int:
    # It downloads, which is exactly what MNEMIQ_LOCAL_ONLY promises mnemiq never does: run it on a
    # connected machine and carry the directory across.
    if settings.local_only:
        print("mnemiq extensions fetch downloads from extensions.duckdb.org, and MNEMIQ_LOCAL_ONLY "
              "is set: run it on a connected machine and copy the directory it writes across.",
              file=sys.stderr)
        return 2
    from mnemiq.duckdb_extensions import ALL_EXTENSIONS, fetch_extensions

    try:
        written = fetch_extensions(args.out, args.names or ALL_EXTENSIONS, platform=args.platform)
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for path in written:
        print(path)
    print(f"Copy {written[0].parent}/ to <extension directory>/{written[0].parent.parent.name}/"
          f"{written[0].parent.name}/ on the local-only machine (by default "
          "~/.duckdb/extensions, for the user mnemiq runs as).", file=sys.stderr)
    return 0


def _cmd_digest_ontology(args) -> int:
    import glob
    import os

    from mnemiq.ontology.digest import digest_ontology  # lazy: the only rdflib importer

    paths: list[str] = []
    for entry in args.ttl:
        if os.path.isdir(entry):
            paths.extend(sorted(glob.glob(os.path.join(entry, "**", "*.ttl"), recursive=True)))
        else:
            paths.append(entry)
    if not paths:
        print("no .ttl files found", file=sys.stderr)
        return 1

    try:
        records = digest_ontology(paths, public=args.public)
    except ImportError:
        print("digest-ontology needs the ontology extra: pip install 'mnemiq[ontology]'",
              file=sys.stderr)
        return 1

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(records.model_dump_json(indent=2))
        fh.write("\n")
    print(
        f"digested {len(paths)} file(s): {len(records.schemes)} scheme(s), "
        f"{sum(len(s.concepts) for s in records.schemes)} concept(s), "
        f"{len(records.definitions)} definition(s) -> {args.out}"
    )
    return 0


def _enrichment_source(settings: Settings):
    """The source `enrich` and `refresh` read, and the adapter they read it through. In Superset
    mode that is Superset itself, as the service user, through the one adapter
    `mnemiq.superset.service` builds, so neither command ever reaches a connection of its own.

    Raises `SourceUnconfigured`, `UnknownSourceKind` or `SupersetConfigError`, each with a sentence.
    """
    from mnemiq.adapters.resolve import SourceUnconfigured, adapter_for, source_spec

    if settings.superset_mode:
        # Imported here and nowhere else in the engine: the module that reads the service key.
        from mnemiq.superset.service import enrichment_adapter, service_credential_from_env

        adapter = enrichment_adapter(settings, service_credential_from_env())
        return source_spec(settings), adapter
    from mnemiq.enrichment.deadline import EnrichDeadline

    spec = source_spec(settings)
    # Every statement enrich and refresh send carries the statement time limit; a cut one is recorded for the report.
    # A Postgres source also gets it as its connection's statement timeout, the bound that stops the server's scan:
    # DuckDB's interrupt, which EnrichDeadline sends, waits for a streaming scan to finish (M152).
    limit = settings.enrich_statement_timeout_s or None
    adapter = adapter_for(spec, settings, statement_timeout_s=limit)
    # A DuckDB copy of Oracle that stopped part way (`scripts/copy_oracle_to_duckdb.py`) can hold new tables beside
    # old keys and comments; one with no record of a copy is any DuckDB file, and is read as before.
    state = adapter.copy_state() if spec.kind == "duckdb" else None
    if state not in (None, "complete"):
        raise SourceUnconfigured(f"source {spec.id!r}: {spec.target} records a copy that did not finish (state "
                                 f"{state!r}): rerun scripts/copy_oracle_to_duckdb.py to finish it, then enrich")
    return spec, EnrichDeadline(adapter, settings.enrich_statement_timeout_s)


def _kept_for_add(settings: Settings, spec):
    """The source's latest snapshot for `enrich --add`, or why --add cannot run. Read before any table is: refused after
    the run, its model calls would be spent for nothing."""
    import dataclasses

    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.store.bootstrap import init_store
    from mnemiq.store.snapshot_store import current_version, load_snapshot

    if settings.superset_mode:
        return None, ("--add is not available in Superset mode: it reads the source again for the joins between "
                      "subsets, and Superset mode opens no source connection of its own")
    con = init_store(settings.store_path, local_only=settings.local_only)
    try:
        version = current_version(con, spec.id)
        kept = load_snapshot(con, version) if version else None
    finally:
        con.close()
    if kept is None:
        return None, (f"source {spec.id!r}: --add needs an earlier snapshot to add to, and the store has none for "
                      "it: run `mnemiq enrich` without --add first")
    # The union's adapter would stop on a kept table the source no longer reports (`TablesNotFound`), after the run.
    # Read within the run's statement limit, as the run's and the union's adapters read: it bounds the connect too.
    every_table = adapter_for(dataclasses.replace(spec, tables=()), settings,
                              statement_timeout_s=settings.enrich_statement_timeout_s or None)
    reported = {t.casefold() for t in every_table.introspect()}
    gone = sorted(b.object_id for b in kept.source_bindings if b.object_id.casefold() not in reported)
    if gone:
        return None, (f"source {spec.id!r}: --add keeps every table the earlier snapshot holds, and the source no "
                      f"longer reports {', '.join(gone)}: run without --add to enrich from scratch")
    return kept, None


def _for_superset_refusal(settings: Settings) -> str | None:
    """Why `enrich --for-superset` cannot run with `settings`, or None: it reads one Oracle source over a direct
    connection, so it is refused in Superset mode and for any other source, before a connection is opened. Raises
    `SourceUnconfigured` for a source configuration that names no one source, with a sentence."""
    from mnemiq.adapters.resolve import source_spec

    if settings.superset_mode:
        return ("--for-superset enriches an Oracle source over a direct connection for a server in Superset mode, and "
                "MNEMIQ_SUPERSET_MCP_URL is set, which enriches through Superset itself: unset it to run "
                "--for-superset")
    spec = source_spec(settings)
    if spec.kind != "oracle":
        return (f"source {spec.id!r} is {spec.kind}, and --for-superset reads Oracle only: a snapshot for Superset "
                "mode on PostgreSQL is enriched through Superset (set MNEMIQ_SUPERSET_MCP_URL and run `mnemiq enrich`)")
    return None


def _add_for_superset_refusal(kept, spec, binding: tuple[str, str] | None) -> str | None:
    """Why `enrich --add` cannot merge this run into `kept`, the source's latest snapshot, or None: a run for Superset
    mode (`binding`, the service and schema it reads) and one not are never merged, nor two for Superset mode from
    another Oracle service or schema, since the merged snapshot's `superset:oracle` job vouches for every table it
    holds. Read before any table is."""
    from mnemiq.superset.settings import SUPERSET_ORACLE_JOB, oracle_source

    job = next((j for j in kept.jobs if j.id == SUPERSET_ORACLE_JOB), None)
    if binding is None:
        if job is None:
            return None
        return (f"source {spec.id!r}: the earlier snapshot was enriched for Superset mode, and --add without "
                "--for-superset would make one Superset mode does not serve: pass --for-superset, or run without "
                "--add")
    earlier = oracle_source(job.detail) if job is not None and job.status == "done" else None
    if earlier is None:
        return (f"source {spec.id!r}: --add --for-superset adds to a snapshot enriched for Superset mode, and the "
                "earlier one was not: run --for-superset without --add first")
    if (earlier.service, earlier.schema) != binding:
        return (f"source {spec.id!r}: the earlier snapshot was enriched for Superset mode from Oracle service "
                f"{earlier.service!r} and schema {earlier.schema!r}, and this connection reads service {binding[0]!r} "
                f"and schema {binding[1]!r}: run without --add to enrich from scratch")
    return None


def _lay_records_and_annotate(snap, certified_set, *, metrics, dictionary, dialect: str, enricher_for, retriever_for,
                              concurrency: int, add: bool = False):
    """From the profile on, as `mnemiq enrich` builds a snapshot: the certified records laid first, then the operator's
    metrics, the model's annotation (the enricher `enricher_for` makes, which writes no field a record states), and the
    dictionary's final word. Raises `MetricsFileError` for a metrics file that does not apply. A measurement builds each of its arms
    through this too, from the profile its enrichment recorded, the model's answers replayed (`eval/measurement.py`)."""
    from mnemiq.enrichment.certified import apply_certified_set
    from mnemiq.enrichment.grounding import apply_dictionary
    from mnemiq.enrichment.metrics_file import apply_metrics_file
    from mnemiq.enrichment.pipeline import content_version
    from mnemiq.enrichment.semantic import enrich_semantic

    snap, protected = apply_certified_set(snap, certified_set)
    # The operator's own metrics, after the certified records, never replacing one. Under --add they name tables of the
    # merged snapshot, not only this run's subset, so they are laid once, over the merge (`reapply_overlays`).
    if metrics is not None and not add:
        snap = apply_metrics_file(snap, metrics, dialect=dialect)
        snap.version = content_version(snap)
    retriever = retriever_for(snap)
    if dictionary:
        # Before the annotation too: that drops a code a lookup named from a personal column, and a code the operator
        # gives a meaning is theirs, whatever the lookup said.
        snap = apply_dictionary(snap, dictionary)
    snap = enrich_semantic(snap, enricher_for(), protected=protected, concurrency=concurrency, retriever=retriever)
    if dictionary:
        snap = apply_dictionary(snap, dictionary)     # the operator's final override
        snap.version = content_version(snap)          # re-version: dict landed after enrich_semantic
    return snap


def _cmd_enrich(settings: Settings, add: bool = False, for_superset: bool = False, recorder=None) -> int:
    from mnemiq.adapters.resolve import SourceUnconfigured, UnknownSourceKind
    from mnemiq.enrichment.enricher import LLMEnricher
    from mnemiq.enrichment.examples import LLMExampleGenerator, enrich_examples
    from mnemiq.enrichment.facts import LLMFactsEnricher, enrich_table_facts
    from mnemiq.enrichment import saving
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.llm.client import LLMClient
    from mnemiq.semantic.values import harvest_values
    from mnemiq.superset.settings import SupersetConfigError

    try:
        if for_superset and (refusal := _for_superset_refusal(settings)) is not None:
            print(refusal, file=sys.stderr)
            return 1
        spec, adapter = _enrichment_source(settings)
    except (SourceUnconfigured, UnknownSourceKind, SupersetConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if getattr(adapter, "unbounded", False):
        print(f"WARNING: source {spec.id!r}: its adapter takes no statement time limit, so enrich reads it without "
              "one", file=sys.stderr)
    # For Superset mode: the service and schema of the Oracle session the tables are read through, which the snapshot's
    # `superset:oracle` job records and a server in Superset mode checks. Read first, before any table.
    binding = None
    if for_superset:
        from mnemiq.enrichment.pipeline import oracle_binding

        try:
            binding = oracle_binding(adapter)
        except Exception as exc:  # noqa: BLE001 -- any failure: no snapshot for Superset mode without the record
            print(f"source {spec.id!r}: the service and current schema of the Oracle session could not be read "
                  f"({exc}), so no snapshot for Superset mode was made", file=sys.stderr)
            return 1
    try:  # now, and not only at the save: this costs nothing yet
        in_use = saving.store_warning(settings)
    except saving.NotSaved as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if in_use is not None and add:
        print(f"source {spec.id!r}: --add reads the earlier snapshot before it starts, and {in_use}: stop it, and run this "
              "again", file=sys.stderr)
        return 1
    if in_use is not None:
        print(f"WARNING: {in_use}, as a running server does. enrich goes on, and saves at its end if the store is free by "
              "then; if not, it keeps what it made in a file for `mnemiq enrich --finish`", file=sys.stderr)
    # Asked once: what the earlier snapshot is held to is what this one records.
    here = [] if settings.superset_mode else place.made_from(spec, settings, adapter)
    kept = None
    if add:
        kept, refusal = _kept_for_add(settings, spec)
        if refusal is None and kept is not None:
            refusal = (_add_for_superset_refusal(kept, spec, binding)
                       or place.elsewhere(settings, spec, kept.made_from, here[0]))
            if refusal is None and here[0].database is None and any(p.database for p in kept.made_from if p.kind == spec.kind):
                refusal = (f"source {spec.id!r}: the earlier snapshot says which database it was made from, and the one connected to "
                           "did not say which it is (the warning above says why): run this again")
            if refusal is None and place.another_copy(kept.made_from, here):
                refusal = (f"source {spec.id!r}: the file it names is not the copy of an Oracle source the earlier snapshot was made on: "
                           "run without --add to enrich from scratch")
        if refusal:
            print(refusal, file=sys.stderr)
            return 1
    # Superset mode reads the source as the service user, whose view of it is no one asking
    # person's: so it reads the catalogue and the counts and harvests no values. No code set, no
    # grounding from the source's labels, no binding probe and no value index, each of which
    # reads a column's values; and the snapshot records the database and schema it was read from.
    superset = settings.superset_mode
    from mnemiq.enrichment.certified import (
        CertifiedSetRefused, certified_concept_schemes, fetch_certified_records,
        require_certified,
    )
    from mnemiq.enrichment.dictionary import load_dictionary
    from mnemiq.enrichment.metrics_file import MetricsFileError, load_metrics_file
    from mnemiq.enrichment.grounding import ground_codes
    from mnemiq.enrichment.pipeline import content_version, profile_outcome
    from mnemiq.feedback.commands import supplied
    from mnemiq.feedback.corrections import CorrectionsError, corrections_path, load_corrections
    from mnemiq.ontology.records import load_records, merge_records

    from mnemiq.adapters.scoped import TablesNotFound
    from mnemiq.enrichment.size_check import exact_profile_refusal
    from mnemiq.enrichment.statistics import profile_report, unapplied_code_meanings

    if spec.profile == "statistics" and settings.enrich_examples:
        print(f'source {spec.id!r}: MNEMIQ_ENRICH_EXAMPLES must be off with "profile": "statistics": the examples '
              "phase runs the queries it writes against the source's tables, and statistics mode reads none of their "
              "rows", file=sys.stderr)
        return 1

    # Before any table is read: an Oracle source whose manifest does not say how to profile it is
    # checked for tables too large to read in full (`size_check`). Every other source reads nothing
    # extra here.
    if not superset:
        try:
            refusal, warning = exact_profile_refusal(spec, adapter)
        except TablesNotFound as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if warning:
            print(f"WARNING: {warning}", file=sys.stderr)
        if refusal:
            print(refusal, file=sys.stderr)
            return 1

    # Given only for a run for Superset mode, so every other run calls the structural pass as it always did.
    for_superset_mode = {"superset_oracle": binding} if binding is not None else {}
    try:
        if superset:
            snap = enrich_structural(adapter, spec.id, harvest_values=False,
                                     superset_source=(adapter.database_id, adapter.schema))
        elif spec.profile == "statistics":
            # Each table from the source's dictionary, except the ones "exact_tables" names.
            snap = enrich_structural(adapter, spec.id, statistics=spec.exact_tables, **for_superset_mode)
        else:
            snap = enrich_structural(adapter, spec.id, **for_superset_mode)
    except TablesNotFound as exc:  # a "tables" or "exact_tables" entry matching nothing: say which (M110)
        print(str(exc), file=sys.stderr)
        return 1
    if not superset:  # which it reads through is `superset:source`'s to say
        snap = snap.model_copy(update={"made_from": here})
    # Read what the profile jobs say BEFORE spending LLM calls on the result or saving it. M59,
    # as corrected: the statuses were already read and REPORTED by the WARNING at the tail of this
    # function, which pre-dates this check. What nobody did was ACT on them -- the run exited 0 and
    # saved the snapshot whatever they said, so a run in which every table failed persisted a
    # zero-column model and the engine then answered "I don't know about any tables" when the truth
    # was "I could not read them".
    summary, warning = profile_report(snap)  # (None, None) unless a table was profiled from statistics
    if summary:
        print(summary)
    if warning:
        print(f"WARNING: {warning}", file=sys.stderr)
    outcome, detail = profile_outcome(snap)
    if outcome in ("unread", "empty"):
        # Both mean the snapshot describes NOTHING, and saving one is the harm: the next `build`
        # and `ask` would read a model of a database nobody could read and answer "I don't know
        # about any tables". `empty` is here for the reason a review gave -- a schema name that
        # matches nothing yields no tables to introspect, so no profile jobs, and it looked
        # identical to a genuinely empty source. The message separates the causes; the exit does
        # not, because neither produces a snapshot worth keeping.
        print(f"enrich failed: {detail}", file=sys.stderr)
        return 1
    # `partial` is NOT reported here: the tail of this function already prints
    # "N table(s) FAILED to profile and were EXCLUDED -- the semantic model is INCOMPLETE",
    # and it did so before this change. Saying it twice in one run is worse than saying it once.
    _dict = load_dictionary(settings.dictionary_path) if settings.dictionary_path else None
    try:  # read before any model call, so a file that cannot be read costs nothing
        _metrics = load_metrics_file(settings.metrics_path) if settings.metrics_path else None
    except MetricsFileError as exc:
        print(f"enrich failed: {exc}", file=sys.stderr)
        return 1
    # Superset mode shows the model no example, so a run for it lays no correction.
    lays_corrections = not (superset or for_superset)
    try:  # read now for the reason the metrics file is, and again as they are laid
        if lays_corrections:
            load_corrections(corrections_path(settings))
    except CorrectionsError as exc:
        print(f"enrich failed: {exc}", file=sys.stderr)
        return 1
    unapplied = unapplied_code_meanings(snap, _dict) if _dict else []
    if unapplied:
        print(f"WARNING: the dictionary gives code meanings for {len(unapplied)} column(s) profiled from Oracle's "
              f"statistics that have no code list, or a list without those codes, so they will not be applied: "
              f"{', '.join(unapplied)}. Name their tables in the source's \"exact_tables\" to read their codes from "
              "the data.", file=sys.stderr)
    _onto = load_records(settings.ontology_records_path) if settings.ontology_records_path else None
    try:
        _certified_set = fetch_certified_records(settings)
    except CertifiedSetRefused as exc:  # before any model call, and nothing saved
        print(f"enrich failed: {exc}", file=sys.stderr)
        return 1
    require_certified(_certified_set, settings)
    _certified = _certified_set.records
    # Governed concept schemes join the local digest before binding + indexing; certified wins.
    _cert_schemes = certified_concept_schemes(_certified)
    if _cert_schemes:
        _onto = merge_records(_onto, _cert_schemes)
    if _onto is not None:
        # Fold the (local + certified) ontology version into the snapshot identity BEFORE the
        # pipeline finalizes snap.version, so a changed governed scheme -- even one that edits a
        # concept label without rebinding any column -- invalidates this cached enrichment (the
        # store key is snap.version). code_scheme carries only the scheme id/label, so the columns
        # alone would not reflect it.
        snap = snap.model_copy(update={"ontology_version": _onto.version})
    if kept is not None and kept.ontology_version != snap.ontology_version:
        # Before grounding reads values and before any model call. The kept tables' code bindings were made under the
        # earlier ontology, and a merged snapshot carries one ontology version for every table.
        print(f"source {spec.id!r}: --add keeps the earlier tables' code bindings, made under ontology version "
              f"{kept.ontology_version or '(none)'}, and this run's is {snap.ontology_version or '(none)'}: run "
              "without --add so every table is bound under one", file=sys.stderr)
        return 1

    # precedence: ontology < correlated < lookup < certified < dictionary
    if not superset:
        snap = ground_codes(adapter, snap, dictionary=None, ontology=_onto)  # local grounding, no dict yet
    elif _onto is not None:
        from mnemiq.ontology.binder import bind_schemes

        # The operator's explicit bindings, which read nothing: no adapter is given, and the
        # binder's own probe, which reads each column's values, is left out.
        snap = bind_schemes(None, snap, _onto, probe=False)
        snap.version = content_version(snap)
    def retriever_for(laid):
        """The ontology's definition grounding for the model's annotation of `laid`, or None."""
        if _onto is None:
            return None
        try:
            from mnemiq.duckdb_extensions import connect_duckdb
            from mnemiq.llm.embeddings import LLMEmbedder
            from mnemiq.semantic.definition_index import (
                DefinitionIndex, DefinitionRetriever, build_definition_index,
            )

            embedder = LLMEmbedder(settings)  # raises if no embed endpoint configured
            # ephemeral: grounding is enrich-time only, not persisted
            gcon = connect_duckdb(local_only=settings.local_only)
            build_definition_index(_onto, laid, gcon, embedder,
                                   max_concepts=settings.definition_index_max_concepts)
            return DefinitionRetriever(DefinitionIndex(gcon), embedder)
        except Exception as exc:  # degrade-to-local: no embedder / no corpus -> no grounding
            logger.warning("enrich grounding disabled: %s", exc)
            return None

    def enricher_for():
        enricher = LLMEnricher(LLMClient(settings))
        # The model's answers every measured arm replays (`eval/measurement.py`).
        return enricher if recorder is None else recorder.recording(enricher)

    if recorder is not None:
        # The profile every measured arm is built from.
        recorder.profiled(snap, metrics=_metrics, dictionary=_dict, dialect=adapter.dialect)
    try:
        snap = _lay_records_and_annotate(snap, _certified_set, metrics=_metrics, dictionary=_dict,
                                         dialect=adapter.dialect, enricher_for=enricher_for, retriever_for=retriever_for,
                                         concurrency=settings.enrich_concurrency, add=add)
    except MetricsFileError as exc:
        print(f"enrich failed: {exc}", file=sys.stderr)
        return 1
    if settings.enrich_facts:
        snap = enrich_table_facts(snap, LLMFactsEnricher(LLMClient(settings)))
    if settings.enrich_examples:
        snap = enrich_examples(
            snap, LLMExampleGenerator(LLMClient(settings)), adapter, dialect=adapter.dialect,
            guard_fanout=settings.guard_fanout,
        )
    from mnemiq.enrichment.deadline import EnrichDeadline, time_limit_job, time_limit_warning

    union = union_for_views = None
    if kept is not None:
        # --add: the run's tables replace their entries in the latest snapshot, every other table keeps its own. The
        # joins are read again over all of them through an adapter scoped to the union, built as the run's is (its
        # reads under the statement time limit): the run's own sees only its subset, and its scoped view keeps only
        # keys with both ends in it. Views are discovered again the way the run discovers them.
        from mnemiq.adapters.resolve import adapter_for
        from mnemiq.enrichment.accumulate import (
            ground_across_subsets, merge_run, reapply_overlays, union_relationships, union_spec, union_views,
            views_spec, without_questions_of_lost_joins,
        )

        ran = snap
        snap, kept_failed = merge_run(kept, snap)
        if not snap.made_from:
            print(f"WARNING: source {spec.id!r}: the earlier snapshot does not say which database it was made from, and the tables "
                  "kept from it may be another's, so this one does not say either: a run without --add makes one that does",
                  file=sys.stderr)
        for table in kept_failed:
            print(f"WARNING: source {spec.id!r}: {table} is kept from the earlier run: its profile failed in this one",
                  file=sys.stderr)
        def scoped(view_of):
            return EnrichDeadline(adapter_for(view_of, settings,
                                              statement_timeout_s=settings.enrich_statement_timeout_s or None),
                                  settings.enrich_statement_timeout_s)

        union = scoped(union_spec(spec, snap))
        relationships, join_job = union_relationships(union, snap, harvest_values=not superset)
        # Views too: the view floor reads `discover:views`, and the run discovered views only within its subset.
        union_for_views = scoped(views_spec(spec, kept, snap))
        views, views_job = union_views(union_for_views, kept, snap)
        snap = snap.model_copy(update={"relationships": relationships, "views": views,
                                       "jobs": [*(j for j in snap.jobs if j.id not in (join_job.id, views_job.id)),
                                                join_job, views_job]})
        # Lookup grounding reads a code's meaning across a join, and no single run saw a join between subsets: every key
        # column's codes are read again over all the joins, as one run over the merged tables reads them.
        snap = ground_across_subsets(union, snap)
        # The certified set and the dictionary reached only the run's subset; laid again over every table, after the
        # join pass so the certified joins it dropped come back.
        try:
            snap = reapply_overlays(snap, _certified_set, _dict, metrics=_metrics, dialect=adapter.dialect)
        except MetricsFileError as exc:
            print(f"enrich failed: {exc}", file=sys.stderr)
            return 1
        snap = without_questions_of_lost_joins(snap, kept, ran)
        snap.version = content_version(snap)

    # The values the value index will hold, read before the time limit's record and the save: a cut among them is the
    # snapshot's record too, and their digest is content (`keyed_by_values`), so a value replaced at the source moves the
    # version, as one kept in `coded_values` does. None read through Superset.
    harvested = None if superset else harvest_values(adapter, snap)
    try:  # the file as it is by now: one retired while the model wrote must not come back
        _corrections = load_corrections(corrections_path(settings)) if lays_corrections else []
    except CorrectionsError as exc:
        print(f"WARNING: no correction is laid: {exc}. Once it is mended, run `mnemiq corrections apply`", file=sys.stderr)
        _corrections = []
    # Over the whole snapshot, --add's merge included: what is checked is what a question would be answered from.
    snap = supplied(settings, snap, adapter, records=_certified_set.records, corrections=_corrections,
                    harvested=lambda: harvested or [])
    # What the statement time limit cut before the save, on the snapshot, the value index's reads included.
    # Under --add the union's reads are cut by the same limit, and one job names both.
    cuts = [c for c in (time_limit_job(a, snap.source_id) for a in (adapter, union, union_for_views) if a is not None)
            if c is not None]
    if cuts:
        cut = cuts[0].model_copy(update={"detail": "; ".join(c.detail for c in cuts if c.detail) or None})
        snap = snap.model_copy(update={"jobs": [*snap.jobs, cut]})
    unsaved, superseded = None, False  # why it could not be saved, and how to save it later
    try:
        con, saved = saving.save_or_keep(settings, saving.Unsaved(
            snapshot=snap, values=harvested, corrections=_corrections if lays_corrections else None, ontology=_onto,
            added_to=None if kept is None else kept.created_at))
    except saving.NotSaved as exc:
        unsaved, superseded = f"the snapshot could not be saved: {exc}", isinstance(exc, saving.Superseded)
    else:
        snap = saved.snapshot
        _say_saved(settings, con, saved)
        con.close()  # the suggestions read the source for a while, and a server or a build may want the store
    # The suggestions are made from each column's values. A newer snapshot has its own, in the same file.
    if _onto is not None and not superset and not superseded:
        try:
            import json
            import os

            from mnemiq.ontology.binder import binding_suggestions_document, suggest_bindings

            suggestions = suggest_bindings(adapter, snap, _onto)
            path = settings.binding_suggestions_path
            if path is None and settings.store_path:
                path = os.path.join(os.path.dirname(settings.store_path) or ".",
                                    "binding-suggestions.json")
            if path:
                with open(path, "w") as fh:
                    json.dump(binding_suggestions_document(snap.source_id, suggestions), fh, indent=2)
                print(f"{len(suggestions)} binding suggestion(s) -> {path}")
        except Exception as exc:  # never fail an enrich run over an advisory artifact
            logger.warning("binding suggestions skipped: %s", exc)
    _say_what_is_missing(snap)
    for extra in (union, union_for_views):
        if extra is not None and (extra_warning := time_limit_warning(extra, snap.source_id)):
            print(extra_warning, file=sys.stderr)
    if warning := time_limit_warning(adapter, snap.source_id):
        print(warning, file=sys.stderr)
    if unsaved is not None:
        print(unsaved, file=sys.stderr)
        return 1
    return 0


def _finish_enrich(settings: Settings, path: str) -> int:
    """`mnemiq enrich --finish`: a run that could not be saved, saved from the file it was kept in."""
    from mnemiq.adapters.resolve import SourceUnconfigured
    from mnemiq.enrichment import saving

    try:
        con, saved = saving.finish(settings, path)
    except (saving.NotSaved, SourceUnconfigured) as exc:
        print(f"nothing saved: {exc}", file=sys.stderr)
        return 1
    _say_saved(settings, con, saved)
    _say_what_is_missing(saved.snapshot)
    return 0


def _say_saved(settings: Settings, con, saved) -> None:
    from mnemiq.feedback.commands import say_left_out

    snap = saved.snapshot
    print(
        f"snapshot {snap.version} ({len(snap.source_bindings)} tables, "
        f"{saved.values} indexed values"
        + (f", {saved.concepts} indexed concepts" if saved.concepts else "")
        + f") -> {settings.store_path}"
    )
    _say_pruned(settings, con, snap.source_id, saved.pruned)
    if snap.corrections:
        print(f"{len(snap.corrections)} approved correction(s) laid")
    say_left_out(snap)
    if saved.not_laid:
        print(f"WARNING: approved since this run read the corrections, so not laid: {', '.join(saved.not_laid)}. Run `mnemiq "
              "corrections apply`", file=sys.stderr)


def _say_what_is_missing(snap) -> None:
    """The warnings a snapshot's own record gives: what failed, and what the model did not answer for."""
    failed = [j.id.removeprefix("profile:") for j in snap.jobs
              if j.kind == "profile" and j.status == "failed"]
    # Columns that failed to MEASURE, which the table warning below cannot cover: their tables
    # succeeded, so they appear nowhere in `failed`, and in the snapshot they are `None` counts --
    # identical to a column whose type cannot be aggregated, which is normal and permanent
    # (**M73**). Reported separately for that reason, and not as an excluded table, because
    # nothing was excluded.
    unmeasured = [f"{j.id.removeprefix('profile:')} ({j.detail})" if j.detail
                  else j.id.removeprefix("profile:")
                  for j in snap.jobs if j.kind == "profile:column" and j.status == "failed"]
    if failed:
        # Never report a silent partial success: a whole class of tables failing (e.g. a missing
        # driver dep for a column type) would otherwise look like a healthy run.
        print(f"WARNING: {len(failed)} table(s) FAILED to profile and were EXCLUDED -- the semantic "
              f"model is INCOMPLETE: {', '.join(sorted(failed))}", file=sys.stderr)
    from mnemiq.enrichment.semantic import semantic_warnings, unclassified_warning

    for line in semantic_warnings(snap):
        print(line, file=sys.stderr)
    if unclassified := unclassified_warning(snap):
        print(unclassified, file=sys.stderr)
    if unmeasured:
        print(f"WARNING: {len(unmeasured)} column(s) could not be MEASURED and carry no counts: "
              f"{', '.join(sorted(unmeasured))}. Their tables are in the model; these columns look "
              "in the snapshot exactly like a column whose type cannot be counted, which is why "
              "this is said out loud", file=sys.stderr)
    from mnemiq.enrichment.pipeline import partition_warning

    if warning := partition_warning(snap):
        print(warning, file=sys.stderr)


def _say_pruned(settings: Settings, con, source_id: str, pruned) -> None:
    """Each value generation an enrich pruned, keeping the source's current and previous (M392): a server still serving
    the snapshot that named one reads no values for it. Under a control database, when it can be read, also whether the
    published snapshot read one, as its replicas then do until the next `mnemiq build` publishes. The control database
    is read for this message alone: unreadable, nothing else changes."""
    if not pruned:
        return
    for generation, version in pruned:
        named = f"snapshot {version}" if version is not None else "no stored snapshot"
        print(f"pruned value generation {generation or '(none: values from before digests)'} ({named}): a server still "
              "serving that snapshot reads no values until `mnemiq build` serves a newer one (and, without a control "
              "database, a restart)")
    if not settings.control_dsn:
        return
    from mnemiq.store import control
    from mnemiq.store.snapshot_store import has_snapshot, load_snapshot

    try:
        published = control.current_pointer(settings.control_dsn, source_id)
    except control.ControlUnavailable:
        return
    if published is None or not has_snapshot(con, published):
        return
    from mnemiq.semantic.values import value_index_digest

    digest = load_snapshot(con, published).value_index_digest
    # The rows the store holds, not this enrich's prunes alone: an earlier enrich may have pruned it.
    held = con.execute("SELECT 1 FROM value_index WHERE source_id = ? AND generation IS NOT DISTINCT FROM ? LIMIT 1",
                       [source_id, digest]).fetchone()
    if held is not None or digest == value_index_digest([]):
        print(f"the published snapshot {published} keeps its values (generation {digest or '(none)'})")
    elif digest is None and all(generation is not None for generation, _version in pruned):
        # A snapshot naming no generation (one enriched through Superset) may hold none from the start: no prune of
        # its rows is in evidence unless this enrich removed unlabelled ones.
        print(f"the published snapshot {published} reads no indexed values: it names no value generation")
    else:
        print(f"the published snapshot {published} reads no values: its generation {digest or '(none)'} was pruned, so "
              "its replicas read none until the next `mnemiq build` publishes")


def _cmd_build(settings: Settings) -> int:
    # The manifest read once, now, before the store is opened: refused before anything is written, and never read again
    # part way through a build, where an edit could change the sources between the indexes and publication.
    settings = settings.pin_sources()
    from mnemiq.store.bootstrap import init_store

    con = init_store(settings.store_path, local_only=settings.local_only)
    try:
        versions = index_latest(settings, con)
        if versions is None:
            return 1
        publish(settings, versions)  # with the store still open, so nobody saves and publishes a newer one before this
        return 0
    finally:
        con.close()


def index_latest(settings: Settings, con, *, saving=None, turn=None) -> list[tuple[str, str]] | None:
    """The index of the deployment's latest snapshots made in the store `con`, and the (source, version) of each for
    `publish`; None, and said, where there is none. `saving` is a snapshot the store does not hold yet, indexed as its
    source's latest and saved with the index or not at all, in its `turn` (`build_indexes`)."""
    from functools import partial

    from mnemiq.llm.embeddings import LLMEmbedder
    from mnemiq.runtime import superset_source_refusal
    from mnemiq.semantic.store import build_indexes
    from mnemiq.store.snapshot_store import current_version, load_snapshot, save_snapshot

    for spec in settings.source_specs():  # by what is written: a build connects to no source
        held = saving if saving is not None and saving.source_id == spec.id else None
        if held is None and (version := current_version(con, spec.id)) is not None:
            held = load_snapshot(con, version)
        if held is None:
            continue
        # As a server in Superset mode does when it starts: published, one it refuses would leave each request refused.
        why = (superset_source_refusal(held, settings) if settings.superset_mode
               else place.elsewhere(settings, spec, held.made_from))
        if why is not None:
            print(why, file=sys.stderr)
            return None
    embedder = LLMEmbedder(settings)
    if len(settings.source_specs()) > 1:
        from mnemiq.store.federated_build import build_federated

        n, n_ex = build_federated(settings, con, embedder, saving, turn)
        print(f"indexed {n} cards, {n_ex} examples (federated) -> {settings.store_path}")
        return [(spec.id, version) for spec in settings.source_specs()
                if (version := current_version(con, spec.id)) is not None]
    # The spec's id, for the reason spelled out in `load_current_snapshot`: `enrich` keys the
    # snapshot by it, and settings.source_id is not reconciled with a manifest's.
    from mnemiq.adapters.resolve import source_spec

    sid = source_spec(settings).id
    version = current_version(con, sid) if saving is None else saving.version
    if version is None:
        print(f"no snapshot for {sid!r} -- run `mnemiq enrich` first", file=sys.stderr)
        return None
    snap = load_snapshot(con, version) if saving is None else saving
    n, n_ex = build_indexes(con, snap, embedder, also=None if saving is None else partial(save_snapshot, con, saving), turn=turn)
    print(f"indexed {n} cards, {n_ex} examples -> {settings.store_path}")
    return [(sid, version)]


def publish(settings: Settings, versions: list[tuple[str, str]]) -> None:
    """Tells the control database, where there is one, which snapshot of each source its replicas are to serve."""
    if settings.control_dsn:
        from mnemiq.store.control import publish_version

        for source_id, version in versions:
            publish_version(settings.control_dsn, source_id, version)


def _cmd_refresh(settings: Settings) -> int:
    from mnemiq.adapters.resolve import SourceUnconfigured, UnknownSourceKind
    from mnemiq.enrichment.refresh import catalog_diff
    from mnemiq.store.bootstrap import init_store
    from mnemiq.store.snapshot_store import current_version, load_snapshot
    from mnemiq.superset.settings import SupersetConfigError

    try:
        spec, adapter = _enrichment_source(settings)
    except (SourceUnconfigured, UnknownSourceKind, SupersetConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    con = init_store(settings.store_path, local_only=settings.local_only)
    version = current_version(con, spec.id)
    if version is None:
        print("no snapshot -- run `mnemiq enrich` first", file=sys.stderr)
        return 1
    from mnemiq.adapters.scoped import TablesNotFound

    snapshot = load_snapshot(con, version)
    # Not enriched again for it: after no more than a renamed host, a refresh on a timer would describe it all anew.
    if (why := place.elsewhere(settings, spec, snapshot.made_from, place.connected(adapter, [spec], settings)[spec.id])) is not None:
        print(why, file=sys.stderr)
        return 1
    try:
        diff = catalog_diff(adapter, snapshot)
    except TablesNotFound as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"added={diff.added} changed={diff.changed} dropped={diff.dropped}")
    # In Superset mode a snapshot the server would not serve, by the check it boots with (read over
    # a direct connection, or through Superset from another database or schema), is out of date
    # however its catalogue compares.
    unserved = False
    if settings.superset_mode:
        from mnemiq.runtime import superset_source_refusal

        unserved = superset_source_refusal(snapshot, settings) is not None
    if not diff.has_changes and not unserved:
        print("catalog unchanged -- nothing to refresh")
        return 0
    if unserved:
        print("the stored snapshot was not enriched through this deployment's Superset database and "
              "schema -- enriching it again")
    # A snapshot enriched directly from Oracle for Superset mode is enriched again for it, as it was.
    from mnemiq.superset.settings import SUPERSET_ORACLE_JOB

    rc = _cmd_enrich(settings, for_superset=any(job.id == SUPERSET_ORACLE_JOB for job in snapshot.jobs))
    if rc == 0:
        rc = _cmd_build(settings)  # build publishes the new version when a control DSN is set
    return rc


def _refused_in_superset_mode(settings: Settings, entry: str, *, writes: bool = False) -> bool:
    """Say why `entry` does not run in Superset mode, or with half a Superset configuration, and return True; return
    False when it may run. Before any runtime is built, so a refusal has opened nothing and asked Superset nothing."""
    from mnemiq.superset.settings import SupersetConfigError, refuse_superset_mode

    try:
        refuse_superset_mode(settings, entry, writes=writes)
    except SupersetConfigError as exc:
        print(str(exc), file=sys.stderr)
        return True
    return False


def _cmd_check_search(settings: Settings, args) -> int:
    """`mnemiq check-search`: the table-search check (`mnemiq.eval.search_check`) over a file of questions with gold SQL,
    asking no model. Prints counts and question ids, and the gold tables' names only with --names."""
    import json

    from mnemiq.eval.search_check import check, render

    try:
        rt = build_runtime(settings)
    except ManifestError:
        raise  # refused in a sentence by `main`, with its exit code
    except (SnapshotMissing, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    with open(args.questions) as fh:
        questions = json.load(fh)
    rows, summary = check(rt, questions, _identity(args, settings))
    report = render(rows, summary, names=args.names)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(report + "\n")
        print(f"check-search: {summary['questions']} questions; the report is in {args.out}")
    else:
        print(report)
    return 0


def _cmd_ask(settings: Settings, args) -> int:
    if _refused_in_superset_mode(settings, "`mnemiq ask`"):
        return 1
    try:
        rt = build_runtime(settings)
    except SnapshotMissing as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        ans = rt.ask(args.question, _identity(args, settings), mode=args.mode, profile=args.profile)
    except UnknownProfile as exc:
        print(f"unknown profile; you may pick: {exc.offered}", file=sys.stderr)
        return 1
    if args.json:
        import json

        from mnemiq.server.serialize import answer_payload

        # The HTTP payload itself, not a fifth hand-built dict. This surface was the one that
        # drifted: its own copy carried answer/deferred/sql/lineage but not `failed` or
        # `reason_code`, so a refusal by the model server read as an answer with no SQL, and a
        # rehearsal script scored a should-decline question "answered" (M128). Sharing the
        # serializer keeps this surface and HTTP from drifting apart. (MCP shares only
        # `verified_state` and still builds its own, narrower dict.)
        print(json.dumps(answer_payload(ans), default=str))
        return 0
    print(ans.answer)
    if ans.trace is not None:
        print(f"\nSQL:\n{ans.trace.asked_sql}")  # M51: as asked, not the policy's rewrite
        # The list never prints without its marker. HTTP and MCP were fixed first and this was
        # missed while the commit message said "the two surfaces a customer actually reads" --
        # there are three, and this is the one a human reads directly. `tables: []` on a
        # function-backed query reads as "nothing was touched"; it means "we could not tell".
        mark = "" if ans.trace.lineage_completeness == "complete" else (
            f"  [lineage {ans.trace.lineage_completeness}"
            + (f": {', '.join(ans.trace.lineage_unresolved + ans.trace.lineage_reasons)}"
               if (ans.trace.lineage_unresolved or ans.trace.lineage_reasons) else "") + "]")
        print(f"\ntables: {ans.trace.tables_used}{mark}  "
              f"({ans.trace.timing.get('total_ms', 0):.0f} ms)")
    return 0


def _cmd_write(settings: Settings, args) -> int:
    if _refused_in_superset_mode(settings, "`mnemiq write`", writes=True):
        return 1
    try:
        rt = build_runtime(settings)
    except SnapshotMissing as exc:
        print(str(exc), file=sys.stderr)
        return 1
    res = rt.write(args.sql, _identity(args, settings))
    if args.json:
        import json

        from mnemiq.server.serialize import write_payload

        # MCP's shape, from the one serializer both use: never the whole WriteResult, which also
        # carries the write as executed (M51).
        print(json.dumps(write_payload(res), default=str))
        return 0
    if res.approved:
        # The disclosure belongs BESIDE the row count, which is what makes it legible: "rows
        # affected: 3" for a request over 47 is an ordinary success until this sentence follows it.
        # Rendered by the shared function so the read and write surfaces cannot drift apart.
        note = disclosure_sentence(res.narrowed)
        print(f"OK: wrote to {res.target} (rows affected: {res.rows_affected})"
              + (f"\n{note}" if note else ""))
    else:
        print(f"refused: {res.refusal}")
    return 0


def _cmd_metrics(settings: Settings) -> int:
    from mnemiq.observability.metrics import NullSink, PostgresSink, aggregate
    from mnemiq.runtime import SnapshotMissing, load_current_snapshot
    from mnemiq.store.bootstrap import init_store

    sink = PostgresSink(settings.control_dsn) if settings.control_dsn else NullSink()
    # The id answers were RECORDED under, taken from the SAME call the runtime takes it from.
    # `Runtime._source_id` reads the loaded snapshot's id, so this loads the snapshot rather than
    # re-deriving the rule -- agreement by construction instead of by my restating it correctly.
    #
    # Two versions of restating it were wrong. `settings.source_id` missed a one-entry manifest, so
    # answers written under `warehouse` were read under `acme`. `source_spec(settings).id` fixed
    # that and broke FEDERATION: a merged snapshot is recorded under `federated`, while
    # `source_spec` answers a different question -- which single source a one-source command acts
    # on -- and returned a member id like `pg`. Both produced an EMPTY metrics view rather than a
    # wrong one, which is the harder kind to see.
    try:
        con = init_store(settings.store_path, local_only=settings.local_only)
        source_id = load_current_snapshot(settings, con)[0].source_id
    except ManifestError:
        raise  # refused in a sentence by `main`, never read as an unknown source
    except SnapshotMissing:
        source_id = settings.source_id or "unknown"
        # Quiet ONLY when the metrics are local. "Nothing enriched, so nothing recorded" was the
        # justification for silencing this, and it holds for a NullSink and nowhere else: with a
        # control DSN the records live in a shared Postgres written by whichever replica answered,
        # so they exist independently of whether THIS machine ever enriched anything. A fresh
        # operator box querying a live control plane is exactly the case -- and it took the silent
        # branch, asked for the wrong id, and showed an empty view with no explanation.
        #
        # Third route to the same wrong key, through the one branch I had argued was safe.
        if settings.control_dsn:
            print(f"warning: no local snapshot, so the source id could not be resolved; showing "
                  f"remote metrics for {source_id!r}, which may not be the id answers were "
                  "recorded under. An empty result below may be that, not an absence of answers",
                  file=sys.stderr)
    except Exception as exc:
        # Anything else means the id is a GUESS, and the guess is `settings.source_id` -- which is
        # exactly the key the two bugs above were about. Falling back to it silently resurrects
        # them by another route: the operator sees an empty view and cannot tell whether no answers
        # were recorded or the wrong question was asked. Absence and failure must not share one
        # signal, which is M59 stated for a CLI instead of a snapshot.
        source_id = settings.source_id or "unknown"
        print(f"warning: could not read the snapshot to resolve the source id ({exc}); showing "
              f"metrics for {source_id!r}, which may not be the id answers were recorded under. "
              "An empty result below may be that, not an absence of answers", file=sys.stderr)
    m = aggregate(sink.recent(source_id, 1000))
    print(f"answers={m.answers} errors={m.errors} prose_failures={m.prose_failures} deferral_rate={m.deferral_rate:.1%} "
          f"cache_hit_rate={m.cache_hit_rate:.1%} p50={m.p50_ms:.0f}ms p95={m.p95_ms:.0f}ms")
    return 0


def _cmd_serve(settings: Settings) -> int:
    from mnemiq.mcp.server import serve
    from mnemiq.superset.settings import SupersetConfigError

    try:
        serve(settings)
    except SupersetConfigError as exc:  # MCP over stdio in Superset mode: refused before anything is built
        print(str(exc), file=sys.stderr)
        return 1
    return 0


# Commands the sources are not pinned for at startup, and whose startup check loads no source scanner. Listed by name,
# so a new command is pinned until it is placed here: one that needs no manifest then fails in a sentence rather than
# one that does reading it more than once.
_UNPINNED = frozenset({
    "eval",  # builds its adapters from the DSN it is given
    # A server reads its sources where it builds its runtime: over stdio at the first tool call, over HTTP at startup
    # and, if its setup is not ready, at a later request. Either way it starts, and the runtime checks its own
    # extensions under MNEMIQ_LOCAL_ONLY.
    "serve",
})


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "enrich" and args.finish is not None and (args.add or args.for_superset):
        parser.error("enrich --finish saves a run as it was made, and takes neither --add nor --for-superset")
    if args.command == "config":  # before from_env(): a template needs no valid config
        print(Settings.env_example(), end="")
        return 0
    if args.command == "digest-ontology":  # likewise: TTL in, JSON out -- no source needed
        return _cmd_digest_ontology(args)
    if args.command == "sweep":  # a sweep reads each deployment from the env file its config names, never this one's
        return _cmd_sweep(args)
    settings = Settings.from_env()
    if args.command == "extensions":  # before the check: it is how a local-only machine passes it
        return _cmd_extensions(settings, args)
    # The one call site for every command that touches a source, a store or an endpoint --
    # `config` and `digest-ontology` never reach this line, which is why they are dispatched
    # above it instead of after. `sweep` does not reach it either: it reads no setting from
    # this environment, only each deployment's own env file, and the engine's profile loader
    # walks the same endpoints under that deployment's MNEMIQ_LOCAL_ONLY for every arm the
    # sweep builds (`local_only_offenders`), refusing any arm that would leave the network.
    # Placed here, before the command dispatch below, an operator's
    # mistyped base URL is a startup error instead of a run that quietly succeeds having sent
    # every schema card off the network. Caught and printed rather than left to surface as a raw
    # traceback: the point of the check is to hand a security reviewer a clean refusal, not a
    # stack trace they have to read past to find the same message.
    # A Verity endpoint holding a user or password is refused here too: no request to it could succeed.
    try:
        # The sources read once, here, before any preflight: every command then reads this one reading, so a manifest
        # edited part way never has the preflight check one deployment and the command run another. A command that
        # reads no source, or reads them where it builds its runtime, is left unpinned (`_UNPINNED`).
        if args.command not in _UNPINNED:
            settings = settings.pin_sources()
        try:
            settings.assert_verity_urls()
            settings.assert_local_only(also=_COMMAND_EXTENSIONS.get(args.command, ()),
                                       sources=args.command not in _UNPINNED,
                                       # a server loads them as it builds its runtime, where it can retry
                                       extensions=args.command != "serve")
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return _run_command(args, settings)
    except ManifestError as exc:  # a manifest the engine cannot read as written: a sentence, never a traceback
        print(f"the sources manifest is refused: {exc}", file=sys.stderr)
        return 2


def _run_command(args, settings: Settings) -> int:
    if args.command == "enrich":
        if args.finish is not None:
            return _finish_enrich(settings, args.finish)
        return _cmd_enrich(settings, add=args.add, for_superset=args.for_superset)
    if args.command == "build":
        return _cmd_build(settings)
    if args.command == "refresh":
        return _cmd_refresh(settings)
    if args.command == "ask":
        return _cmd_ask(settings, args)
    if args.command == "check-search":
        return _cmd_check_search(settings, args)
    if args.command == "write":
        return _cmd_write(settings, args)
    if args.command in ("feedback", "corrections"):
        from mnemiq.feedback import commands

        return getattr(commands, args.command)(settings, args)
    if args.command == "metrics":
        return _cmd_metrics(settings)
    if args.command == "serve":
        if args.http:
            from mnemiq.server.app import serve_http

            return serve_http(settings, host=args.host, port=args.port) or 0
        return _cmd_serve(settings)
    if args.command == "eval":
        from mnemiq.eval.run import run_acme

        return run_acme(settings, golden=args.golden, gate=args.gate, record=args.record)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
