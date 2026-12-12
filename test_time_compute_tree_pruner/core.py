"""Core state deduplication, PUCT-style scoring, and token-budget tree pruning."""
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Sequence


class NodeStatus(str, Enum):
    FRONTIER = "frontier"
    TERMINAL = "terminal"
    PRUNED_DUPLICATE = "pruned_duplicate"
    PRUNED_SCORE = "pruned_score"
    PRUNED_DEPTH = "pruned_depth"
    PRUNED_BEAM = "pruned_beam"
    PRUNED_BUDGET = "pruned_budget"


class PruneError(ValueError):
    """Raised on invalid pruner configuration or candidate node parameters."""


@dataclass(frozen=True)
class PrunerConfig:
    beam_width_k: int = 4
    total_token_budget: int = 8192
    min_verifier_score: float = 0.25
    exploration_c: float = 0.15
    depth_decay: float = 0.04
    max_depth: int = 8
    dedupe_whitespace: bool = True

    def __post_init__(self) -> None:
        if self.beam_width_k < 1 or self.total_token_budget < 1:
            raise PruneError("beam_width_k and total_token_budget must be >= 1")
        if not (0.0 <= self.min_verifier_score <= 1.0):
            raise PruneError("min_verifier_score must be in [0.0, 1.0]")
        if self.max_depth < 1:
            raise PruneError("max_depth must be >= 1")


@dataclass
class CandidateNode:
    node_id: str
    parent_id: Optional[str]
    depth: int
    state_text: str
    verifier_score: float
    prior_prob: float = 0.5
    estimated_tokens: int = 512
    visit_count: int = 1
    is_terminal: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.depth < 0:
            raise PruneError("depth must be >= 0")
        if not (0.0 <= self.verifier_score <= 1.0):
            raise PruneError("verifier_score must be in [0.0, 1.0]")
        if not (0.0 <= self.prior_prob <= 1.0):
            raise PruneError("prior_prob must be in [0.0, 1.0]")
        if self.estimated_tokens < 1 or self.visit_count < 1:
            raise PruneError("estimated_tokens and visit_count must be >= 1")


@dataclass
class PruneDecision:
    node_id: str
    status: NodeStatus
    utility_score: float
    allocated_tokens: int
    canonical_hash: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "status": self.status.value,
            "utility_score": round(self.utility_score, 5),
            "allocated_tokens": self.allocated_tokens,
            "canonical_hash": self.canonical_hash,
            "reason": self.reason,
        }


@dataclass
class PruneReport:
    selected_frontier: List[CandidateNode]
    terminal_candidates: List[CandidateNode]
    best_terminal: Optional[CandidateNode]
    decisions: List[PruneDecision]
    deduped_count: int
    pruned_count: int
    allocated_tokens: int
    remaining_budget: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_frontier_ids": [n.node_id for n in self.selected_frontier],
            "terminal_ids": [n.node_id for n in self.terminal_candidates],
            "best_terminal_id": self.best_terminal.node_id if self.best_terminal else None,
            "deduped_count": self.deduped_count,
            "pruned_count": self.pruned_count,
            "allocated_tokens": self.allocated_tokens,
            "remaining_budget": self.remaining_budget,
            "decisions": [d.to_dict() for d in self.decisions],
        }


_WS_RE = re.compile(r"\s+")


class ComputeTreePruner:
    """Prunes and budgets Best-of-N / Tree-of-Thought search frontiers."""

    def __init__(self, config: Optional[PrunerConfig] = None) -> None:
        self.config = config or PrunerConfig()

    def canonical_hash(self, state_text: str) -> str:
        text = state_text.strip()
        if self.config.dedupe_whitespace:
            text = _WS_RE.sub(" ", text)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def utility_score(self, node: CandidateNode, total_visits: int) -> float:
        explore = (
            self.config.exploration_c
            * node.prior_prob
            * math.sqrt(max(1, total_visits))
            / (1.0 + node.visit_count)
        )
        penalty = self.config.depth_decay * node.depth
        return round(node.verifier_score + explore - penalty, 6)

    def prune(self, candidates: Sequence[CandidateNode]) -> PruneReport:
        """Deduplicate, score, prune, and allocate token budget across candidates."""
        if not candidates:
            return PruneReport([], [], None, [], 0, 0, 0, self.config.total_token_budget)

        seen_ids = set()
        for c in candidates:
            if c.node_id in seen_ids:
                raise PruneError(f"Duplicate node_id: {c.node_id!r}")
            seen_ids.add(c.node_id)

        total_visits = sum(c.visit_count for c in candidates)
        scored = [
            (self.utility_score(c, total_visits), self.canonical_hash(c.state_text), c)
            for c in candidates
        ]

        # Keep highest-utility representative per canonical state hash
        best_by_hash: Dict[str, tuple] = {}
        decisions_map: Dict[str, PruneDecision] = {}
        deduped_count = 0

        for util, chash, node in sorted(scored, key=lambda item: (item[0], item[2].verifier_score), reverse=True):
            if chash in best_by_hash:
                deduped_count += 1
                winner_id = best_by_hash[chash][2].node_id
                decisions_map[node.node_id] = PruneDecision(
                    node_id=node.node_id,
                    status=NodeStatus.PRUNED_DUPLICATE,
                    utility_score=util,
                    allocated_tokens=0,
                    canonical_hash=chash,
                    reason=f"equivalent_to:{winner_id}",
                )
            else:
                best_by_hash[chash] = (util, chash, node)

        terminals: List[CandidateNode] = []
        expandable: List[tuple] = []

        for util, chash, node in best_by_hash.values():
            if node.verifier_score < self.config.min_verifier_score:
                decisions_map[node.node_id] = PruneDecision(
                    node.node_id, NodeStatus.PRUNED_SCORE, util, 0, chash, "below_min_verifier_score"
                )
                continue
            if node.is_terminal:
                terminals.append(node)
                decisions_map[node.node_id] = PruneDecision(
                    node.node_id, NodeStatus.TERMINAL, util, 0, chash, "verified_terminal_candidate"
                )
                continue
            if node.depth >= self.config.max_depth:
                decisions_map[node.node_id] = PruneDecision(
                    node.node_id, NodeStatus.PRUNED_DEPTH, util, 0, chash, "reached_max_depth"
                )
                continue
            expandable.append((util, chash, node))

        expandable.sort(key=lambda item: (item[0], item[2].verifier_score), reverse=True)
        selected: List[CandidateNode] = []
        budget_left = self.config.total_token_budget
        allocated_total = 0

        for idx, (util, chash, node) in enumerate(expandable):
            if len(selected) >= self.config.beam_width_k:
                decisions_map[node.node_id] = PruneDecision(
                    node.node_id, NodeStatus.PRUNED_BEAM, util, 0, chash, f"outside_top_k:{self.config.beam_width_k}"
                )
                continue
            if node.estimated_tokens > budget_left:
                decisions_map[node.node_id] = PruneDecision(
                    node.node_id, NodeStatus.PRUNED_BUDGET, util, 0, chash, "exceeds_remaining_token_budget"
                )
                continue
            selected.append(node)
            budget_left -= node.estimated_tokens
            allocated_total += node.estimated_tokens
            decisions_map[node.node_id] = PruneDecision(
                node.node_id, NodeStatus.FRONTIER, util, node.estimated_tokens, chash, f"selected_rank:{len(selected)}"
            )

        terminals.sort(key=lambda n: n.verifier_score, reverse=True)
        best_terminal = terminals[0] if terminals else None
        ordered_decisions = [decisions_map[c.node_id] for c in candidates]
        pruned_count = sum(
            1 for d in ordered_decisions if d.status not in (NodeStatus.FRONTIER, NodeStatus.TERMINAL)
        )

        return PruneReport(
            selected_frontier=selected,
            terminal_candidates=terminals,
            best_terminal=best_terminal,
            decisions=ordered_decisions,
            deduped_count=deduped_count,
            pruned_count=pruned_count,
            allocated_tokens=allocated_total,
            remaining_budget=budget_left,
        )
