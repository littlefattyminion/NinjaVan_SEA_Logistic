"""
SEA Address Pipeline — Demo & CLI Runner
=========================================
Run this file directly to see the pipeline in action:

    python run_demo.py                    # run built-in demo cases
    python run_demo.py --address "..."    # parse a single address
    python run_demo.py --batch input.csv  # process a CSV file
    python run_demo.py --json             # output as JSON
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path

from sea_address_agent import (
    Country,
    ParsedAddress,
    RoutingAction,
    SEAAddressAgent,
)

# ── ANSI colours (auto-disabled on Windows / non-tty) ────────────────────────
_USE_COLOR = sys.stdout.isatty() and sys.platform != "win32"

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text

GREEN  = lambda t: _c("32", t)
YELLOW = lambda t: _c("33", t)
RED    = lambda t: _c("31", t)
CYAN   = lambda t: _c("36", t)
BOLD   = lambda t: _c("1",  t)
DIM    = lambda t: _c("2",  t)


# ── Built-in demo addresses ───────────────────────────────────────────────────
DEMO_ADDRESSES = [
    # Philippines — misspelling + abbreviation
    "blk 12 lot 8 mabuhay st. brgy. san isidro labrador paranaque city metro manila 1700",
    # Philippines — garbled, missing postal
    "unt 5 blk34 near the church san jose subd. paranaque ncr philipines",
    # Indonesia — full
    "jl raya bogor km 25 no 47 rt 003 rw 011 kelurahan ciracas jakarta timur 13740",
    # Vietnam — abbreviations
    "123 duong nguyen hue phuong ben nghe quan 1 tp ho chi minh 700000",
    # Malaysia — full
    "No 7 jln tun razak brickfields kuala lumpur 50470 wilayah persekutuan",
    # Thailand
    "88/2 moo 5 tambon nong prue amphoe banglamung chonburi 20150",
    # Singapore
    "Blk 432 Hougang Ave 6 #08-123 Singapore 530432",
    # Very poor quality — triggers reject
    "near the market",
]


# ── Pretty printer ────────────────────────────────────────────────────────────

def _score_color(score: int) -> str:
    if score >= 80:
        return GREEN(str(score))
    if score >= 50:
        return YELLOW(str(score))
    return RED(str(score))


def _routing_label(action: RoutingAction) -> str:
    labels = {
        RoutingAction.AUTO_ACCEPT:  GREEN("✔  AUTO-ACCEPT"),
        RoutingAction.NEEDS_REVIEW: YELLOW("⚠  NEEDS REVIEW"),
        RoutingAction.REJECT:       RED("✘  REJECT / RE-COLLECT"),
    }
    return labels[action]


def print_result(result: ParsedAddress, index: int = 0) -> None:
    width = 72
    print()
    print(BOLD("─" * width))
    print(BOLD(f"  Address #{index + 1}"))
    print("─" * width)

    print(f"  {DIM('Input:'):20s} {result.raw_input}")
    print(f"  {DIM('Country / Lang:'):20s} {result.detected_country.value} · "
          f"{result.detected_language}")
    print()

    # Quality scores
    q = result.quality
    print(f"  {BOLD('Quality Scores')}")
    bars = [
        ("Overall",        q.overall),
        ("Completeness",   q.completeness),
        ("Confidence",     q.confidence),
        ("Deliverability", q.deliverability),
    ]
    for label, score in bars:
        bar_len  = score // 5          # max 20 chars
        bar_fill = "█" * bar_len + "░" * (20 - bar_len)
        print(f"  {DIM(label + ':'):20s} {_score_color(score):>3}  {DIM(bar_fill)}")

    print(f"\n  {DIM('Routing:'):20s} {_routing_label(q.routing_action)}")

    # Components
    if result.components:
        print(f"\n  {BOLD('Extracted Components')}")
        for comp in result.components:
            conf_str = f"{int(comp.confidence * 100)}%"
            corrected = " [corrected]" if comp.corrected else ""
            print(f"  {DIM(comp.type.value + ':'):22s} {CYAN(comp.value)}"
                  f"  {DIM(conf_str + corrected)}")

    # Standardized
    print(f"\n  {BOLD('Standardized Address')}")
    for line in result.standardized_multiline:
        print(f"    {GREEN(line)}")

    # Issues
    if result.issues:
        print(f"\n  {BOLD('Issues')}")
        for issue in result.issues:
            print(f"  {YELLOW('⚠')}  {issue}")

    # Corrections
    if result.corrections:
        print(f"\n  {BOLD('Corrections Applied')}")
        for c in result.corrections:
            print(f"  {DIM(c.original):25s} → {CYAN(c.corrected)}  {DIM('(' + c.type + ')')}")

    print("─" * width)


# ── Batch CSV processing ──────────────────────────────────────────────────────

def process_csv(input_path: str, output_path: str, agent: SEAAddressAgent) -> None:
    in_file  = Path(input_path)
    out_file = Path(output_path)

    addresses: list[str] = []
    with in_file.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
        # Try to find address column
        addr_col = next(
            (col for col in fieldnames
             if "address" in col.lower() or "addr" in col.lower()),
            fieldnames[0] if fieldnames else None,
        )
        if addr_col is None:
            print(RED("Error: could not detect address column in CSV."))
            sys.exit(1)
        addresses = [row[addr_col] for row in rows]

    results = agent.process_batch(addresses)

    out_cols = [
        "original_address", "standardized_line", "detected_country",
        "quality_score", "completeness_score", "confidence_score",
        "deliverability_score", "routing_action", "issues",
    ]

    with out_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_cols)
        writer.writeheader()
        for addr, result in zip(addresses, results):
            d = result.to_dict()
            writer.writerow({
                "original_address":   addr,
                "standardized_line":  d["standardized_line"],
                "detected_country":   d["detected_country"],
                "quality_score":      d["quality_score"],
                "completeness_score": d["completeness_score"],
                "confidence_score":   d["confidence_score"],
                "deliverability_score": d["deliverability_score"],
                "routing_action":     d["routing_action"],
                "issues":             "; ".join(d["issues"]),
            })

    print(GREEN(f"\n✔  Processed {len(results)} addresses → {out_file}"))

    # Summary stats
    actions = [r.quality.routing_action for r in results]
    auto   = actions.count(RoutingAction.AUTO_ACCEPT)
    review = actions.count(RoutingAction.NEEDS_REVIEW)
    reject = actions.count(RoutingAction.REJECT)
    total  = len(results)
    print(f"\n  {GREEN('Auto-accept:')}  {auto:>4}  ({auto/total*100:.0f}%)")
    print(f"  {YELLOW('Needs review:')} {review:>4}  ({review/total*100:.0f}%)")
    print(f"  {RED('Reject:')}        {reject:>4}  ({reject/total*100:.0f}%)\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SEA Address Intelligence Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
            Examples:
              python run_demo.py
              python run_demo.py --address "blk 12 lot 8 mabuhay st paranaque 1700"
              python run_demo.py --address "jl raya bogor no 47 jakarta 13740" --country ID
              python run_demo.py --batch addresses.csv --output results.csv
              python run_demo.py --json
        """),
    )
    parser.add_argument("--address", "-a", help="Parse a single address")
    parser.add_argument("--country", "-c", help="Country code hint (PH/ID/VN/MY/TH/SG)")
    parser.add_argument("--batch",   "-b", help="Path to input CSV file for batch processing")
    parser.add_argument("--output",  "-o", help="Output CSV path (default: results.csv)",
                        default="results.csv")
    parser.add_argument("--json",    "-j", action="store_true",
                        help="Output as JSON (single address or demo batch)")
    args = parser.parse_args()

    agent = SEAAddressAgent()

    # Single address mode
    if args.address:
        country_hint = Country(args.country) if args.country else None
        result = agent.process(args.address, country_hint)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print_result(result, 0)
        return

    # Batch CSV mode
    if args.batch:
        process_csv(args.batch, args.output, agent)
        return

    # Default: run all demo addresses
    print(BOLD("\n  SEA Address Intelligence Pipeline — Demo"))
    print(DIM("  Processes multilingual SEA addresses through 6-stage NLP pipeline\n"))

    results = agent.process_batch(DEMO_ADDRESSES)

    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
        return

    for i, result in enumerate(results):
        print_result(result, i)

    # Summary
    actions = [r.quality.routing_action for r in results]
    auto   = actions.count(RoutingAction.AUTO_ACCEPT)
    review = actions.count(RoutingAction.NEEDS_REVIEW)
    reject = actions.count(RoutingAction.REJECT)

    print(f"\n  {BOLD('Batch Summary')} — {len(results)} addresses processed")
    print(f"  {GREEN('✔  Auto-accept:')}  {auto}")
    print(f"  {YELLOW('⚠  Needs review:')} {review}")
    print(f"  {RED('✘  Reject:')}        {reject}\n")


if __name__ == "__main__":
    main()
