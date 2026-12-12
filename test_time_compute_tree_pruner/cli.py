"""CLI for Test-Time Compute Tree Pruner."""
import argparse
import json
from typing import List, Optional
from .core import CandidateNode, ComputeTreePruner, PrunerConfig


def _demo_nodes() -> List[CandidateNode]:
    return [
        CandidateNode("root-a", None, 1, "return sorted(items)", verifier_score=0.91, prior_prob=0.5, estimated_tokens=800),
        CandidateNode("root-a-dup", None, 1, "return   sorted(items)  ", verifier_score=0.75, prior_prob=0.3, estimated_tokens=800),
        CandidateNode("root-b", None, 1, "items.sort(); return items", verifier_score=0.84, prior_prob=0.4, estimated_tokens=900),
        CandidateNode("root-c-bad", None, 1, "return None", verifier_score=0.10, prior_prob=0.2, estimated_tokens=400),
        CandidateNode("term-ok", "root-a", 2, "def f(items): return sorted(items)", verifier_score=0.98, prior_prob=0.7, estimated_tokens=200, is_terminal=True),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prune and budget test-time compute tree search branches")
    parser.add_argument("--nodes", help="Optional JSON file of CandidateNode records")
    parser.add_argument("--beam-k", type=int, default=2)
    parser.add_argument("--token-budget", type=int, default=2000)
    args = parser.parse_args(argv)

    if args.nodes:
        with open(args.nodes, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        nodes = [CandidateNode(**item) for item in raw]
    else:
        nodes = _demo_nodes()

    cfg = PrunerConfig(beam_width_k=args.beam_k, total_token_budget=args.token_budget)
    report = ComputeTreePruner(cfg).prune(nodes)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
