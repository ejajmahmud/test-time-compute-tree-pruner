import contextlib
import io
import json
import unittest
from test_time_compute_tree_pruner import (
    CandidateNode,
    ComputeTreePruner,
    NodeStatus,
    PruneError,
    PrunerConfig,
)
from test_time_compute_tree_pruner.cli import main


class TestTestTimeComputeTreePruner(unittest.TestCase):
    def test_deduplicates_whitespace_equivalent_states_keeping_best(self):
        nodes = [
            CandidateNode("low", None, 1, "return a + b", verifier_score=0.60, estimated_tokens=300),
            CandidateNode("high", None, 1, "return   a +   b", verifier_score=0.92, estimated_tokens=300),
        ]
        rep = ComputeTreePruner(PrunerConfig(beam_width_k=4, total_token_budget=2000)).prune(nodes)
        self.assertEqual(rep.deduped_count, 1)
        self.assertEqual([n.node_id for n in rep.selected_frontier], ["high"])
        by_id = {d.node_id: d for d in rep.decisions}
        self.assertEqual(by_id["low"].status, NodeStatus.PRUNED_DUPLICATE)

    def test_prunes_below_floor_and_exceeding_max_depth(self):
        nodes = [
            CandidateNode("weak", None, 1, "bad", verifier_score=0.10, estimated_tokens=200),
            CandidateNode("deep", None, 5, "too deep", verifier_score=0.80, estimated_tokens=200),
            CandidateNode("good", None, 2, "good", verifier_score=0.80, estimated_tokens=200),
        ]
        rep = ComputeTreePruner(PrunerConfig(min_verifier_score=0.25, max_depth=5)).prune(nodes)
        by_id = {d.node_id: d for d in rep.decisions}
        self.assertEqual(by_id["weak"].status, NodeStatus.PRUNED_SCORE)
        self.assertEqual(by_id["deep"].status, NodeStatus.PRUNED_DEPTH)
        self.assertEqual([n.node_id for n in rep.selected_frontier], ["good"])

    def test_beam_width_and_token_budget_caps(self):
        nodes = [
            CandidateNode("n1", None, 1, "s1", verifier_score=0.95, estimated_tokens=700),
            CandidateNode("n2", None, 1, "s2", verifier_score=0.85, estimated_tokens=700),
            CandidateNode("n3", None, 1, "s3", verifier_score=0.75, estimated_tokens=200),
        ]
        rep = ComputeTreePruner(PrunerConfig(beam_width_k=2, total_token_budget=1000)).prune(nodes)
        # n1 fits (700 <= 1000), n2 exceeds remaining 300, n3 fits within beam_width_k=2!
        self.assertEqual([n.node_id for n in rep.selected_frontier], ["n1", "n3"])
        self.assertEqual(rep.allocated_tokens, 900)
        self.assertEqual(rep.remaining_budget, 100)

    def test_terminal_candidates_selected_separately(self):
        nodes = [
            CandidateNode("t1", None, 2, "done1", verifier_score=0.82, is_terminal=True),
            CandidateNode("t2", None, 2, "done2", verifier_score=0.97, is_terminal=True),
            CandidateNode("f1", None, 1, "open", verifier_score=0.70, is_terminal=False),
        ]
        rep = ComputeTreePruner().prune(nodes)
        self.assertEqual(rep.best_terminal.node_id, "t2")
        self.assertEqual([n.node_id for n in rep.selected_frontier], ["f1"])

    def test_validation_errors(self):
        with self.assertRaises(PruneError):
            PrunerConfig(beam_width_k=0)
        with self.assertRaises(PruneError):
            CandidateNode("x", None, 0, "a", verifier_score=1.5)
        with self.assertRaises(PruneError):
            ComputeTreePruner().prune([
                CandidateNode("dup", None, 0, "a", 0.5),
                CandidateNode("dup", None, 0, "b", 0.6),
            ])

    def test_cli_demo_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["best_terminal_id"], "term-ok")
        self.assertEqual(out["deduped_count"], 1)
