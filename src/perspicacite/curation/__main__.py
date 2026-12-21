"""Prepare private LLM packets or process one local curation wave."""

import argparse
import json
import tempfile
from pathlib import Path

from perspicacite.curation.cycle import Article
from perspicacite.curation.runner import execute


def prepare(
    inputs: Path,
    output: Path,
    xml: Path | None,
    reviews: Path | None = None,
    contexts: Path | None = None,
) -> int:
    """Materialize private packets without contacting a model or writing a ledger."""
    from perspicacite.curation.hybrid import load_tables, packet

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp) / "packets"
        directory.mkdir(mode=0o700)
        dois = set()
        waves = set()
        sources = sorted(inputs.glob("*.json"))
        if reviews is not None and {p.name for p in sources} != {
            p.name for p in reviews.glob("*.json")
        }:
            raise ValueError("Expected one first-pass review per source")
        if contexts is not None and (
            reviews is None
            or {p.name for p in sources} != {p.name for p in contexts.glob("*.json")}
        ):
            raise ValueError("Expected one matching context per source")
        for source in sources:
            article = Article.model_validate_json(source.read_bytes())
            if source.stem != article.case_id or article.doi in dois:
                raise ValueError("Duplicate or misnamed input")
            dois.add(article.doi)
            waves.add(article.wave)
            req = packet(article, load_tables(article, xml))
            if contexts is not None:
                from perspicacite.curation.entities import document_packet
                from perspicacite.curation.resolution import disambiguate

                rows = disambiguate(
                    req,
                    json.loads((reviews / source.name).read_bytes()),
                    json.loads((contexts / source.name).read_bytes()),
                )
                req = document_packet(req, rows)
            elif reviews is not None:
                from perspicacite.curation.resolution import resolution_packet

                req = resolution_packet(req, json.loads((reviews / source.name).read_bytes()))
            path = directory / source.name
            path.touch(mode=0o600, exist_ok=False)
            path.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
        if len(waves) != 1:
            raise ValueError("Supply a single non-empty wave")
        directory.rename(output)
    return len(dois)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="One Article JSON per document")
    parser.add_argument("--output", type=Path, required=True, help="New, private directory")
    parser.add_argument("--kg-python", type=Path, help="Trusted KGmemory interpreter")
    parser.add_argument("--prior", type=Path, help="Verified T0 directory for a T1 run")
    parser.add_argument("--xml", type=Path, help="Directory of pinned PMC version.xml files")
    parser.add_argument(
        "--revision-predecessors",
        type=Path,
        help="Case IDs to pinned source SHA-256 values for an explicit same-DOI review",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Write private model packets only")
    mode.add_argument("--reviews", type=Path, help="Hybrid mode, one structured review per case")
    context = parser.add_mutually_exclusive_group()
    context.add_argument(
        "--prepare-context", action="store_true", help="Prepare a second reading of --reviews"
    )
    context.add_argument("--contexts", type=Path, help="One context response per reviewed article")
    doc = parser.add_mutually_exclusive_group()
    doc.add_argument(
        "--prepare-document", action="store_true", help="Prepare a private entity review"
    )
    doc.add_argument(
        "--documents", type=Path, help="Document-level mentions and corrections per case"
    )
    args = vars(parser.parse_args())
    if args["revision_predecessors"] is not None:
        from perspicacite.asb import read_predecessors

        if not args["prior"]:
            parser.error("--revision-predecessors requires --prior")
        args["revision_predecessors"] = read_predecessors(args["revision_predecessors"])
    prepare_document = args.pop("prepare_document")
    if (prepare_document or args["documents"] is not None) and args["contexts"] is None:
        parser.error("Document resolution requires --contexts")
    prepare_context = args.pop("prepare_context")
    if (prepare_context or args["contexts"] is not None) and args["reviews"] is None:
        parser.error("--prepare-context and --contexts require --reviews")
    if args.pop("prepare") or prepare_context or prepare_document:
        if args["prior"]:
            parser.error("--prior is only used when processing a wave")
        n = prepare(
            args["inputs"],
            args["output"],
            args["xml"],
            args["reviews"] if prepare_context or prepare_document else None,
            args["contexts"] if prepare_document else None,
        )
        print(json.dumps({"packets": n}))
        return
    if not args["kg_python"]:
        parser.error("--kg-python is required for processing a wave")
    print(json.dumps(execute(**args)))


if __name__ == "__main__":
    main()
