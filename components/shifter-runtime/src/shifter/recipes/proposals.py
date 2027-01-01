"""The proposal strategy: how a round's window is made of what a drafter offers. For every method, model and GPU.

A drafter (`shifter.recipes.drafting.Drafter`) knows candidates and how likely each is. Everything after that is here, once: whether the window is a line
or a tree (`best_first`), how many rows are worth their time (`WindowPolicy`, `SharedWidth`), and that every backend and placement decides alike
(`ProposalStrategy`). What a window may be is the verifier's to say (`takes_trees`, `tree_side_depth`): no kernel's limit is written down here.

A method joins in one of two ways. `CandidateDrafter` is the plain one: the subclass answers `offer` with an `Offer` for each sequence and has nothing
to do with windows. A native engine that drafts and verifies in one submission uses the same `WindowPolicy` (`row_worth`, `trust`) for the rule its card
applies, and returns `Draft`s. Acceptance, commit and rollback follow the window's rows (`Window`, `SpeculativeProposal.path`), whoever made it.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from shifter.recipes.contracts import DrafterState

@dataclass(frozen=True)
class Window:
    """One sequence's verification window: row 0 is the pending token, rows 1.. the proposals.

    `parents[i]` is the row whose continuation row i is (-1 for row 0). A linear window is the chain (-1, 0, 1, ...)."""

    tokens: tuple[int, ...]
    parents: tuple[int, ...]

    @classmethod
    def chain(cls, pending: int, proposals: Sequence[int]) -> "Window":
        tokens = (int(pending), *map(int, proposals))
        return cls(tokens, tuple(range(-1, len(tokens) - 1)))

    @classmethod
    def of(cls, tokens: Sequence[int], tree: Sequence[int] = ()) -> "Window":
        """The window whose rows are `tokens`, with the parents `tree` (`Draft.tree`; (): a line)."""
        return cls(tuple(map(int, tokens)), tuple(tree) or tuple(range(-1, len(tokens) - 1)))

    def histories(self, before: Sequence[int], keep: int) -> tuple[list[list[int]], list[list[int]]]:
        """The last `keep` tokens of the text in front of every row and behind it, where `before` is the text in front of the window."""
        first, front, behind = list(before)[-keep:] if keep else [], [], []
        for parent, token in zip(self.parents, self.tokens):
            front.append(behind[parent] if parent >= 0 else first)
            behind.append([*front[-1], token][-keep:] if keep else [])
        return front, behind

    @property
    def linear(self) -> bool:
        return self.parents == tuple(range(-1, len(self.tokens) - 1))

    @property
    def line(self) -> int:
        """Rows of the leading chain, the pending token included."""
        rows = 1
        while rows < len(self.parents) and self.parents[rows] == rows - 1:
            rows += 1
        return rows

    @property
    def depths(self) -> tuple[int, ...]:
        """Each row's distance from the pending token: its position in the text, less that of row 0."""
        out = [0]
        for parent in self.parents[1:]:
            out.append(out[parent] + 1)
        return tuple(out)

    @property
    def tree(self) -> tuple[int, ...]:
        """The parents as a `Draft` carries them: () for a line."""
        return () if self.linear else self.parents

    @classmethod
    def grown(cls, pending: int, nodes: Sequence["Node"]) -> "Window":
        """The window of a best-first tree. Each row's likeliest continuation follows it, so the likeliest path has the first rows, those of a chain
        window: a target that confirms it finds every row at its place."""
        children: dict[int, list[int]] = {}
        for index, node in enumerate(nodes):
            children.setdefault(node.parent, []).append(index)
        tokens, parents, stack = [int(pending)], [-1], [(index, 0) for index in reversed(children.get(-1, ()))]
        while stack:
            index, parent = stack.pop()
            tokens.append(int(nodes[index].token))
            parents.append(parent)
            row = len(tokens) - 1
            stack.extend((child, row) for child in reversed(children.get(index, ())))
        return cls(tuple(tokens), tuple(parents))

    def accepted(self, winners: Sequence[int]) -> tuple[int, ...]:
        """The rows that `winners` (the target's choice behind every row) confirms: a path from row 0. The choice behind its last row is
        the next pending token."""
        children = {(parent, token): row for row, (parent, token) in enumerate(zip(self.parents, self.tokens)) if row}
        path = [0]
        while (row := children.get((path[-1], int(winners[path[-1]])))) is not None:
            path.append(row)
        return tuple(path)

    def __post_init__(self):
        if not self.tokens or len(self.parents) != len(self.tokens) or self.parents[0] != -1:
            raise ValueError("a window starts at its pending token")
        if any(not 0 <= parent < row for row, parent in enumerate(self.parents) if row):
            raise ValueError("a window row's parent must be an earlier row")


class Draft(list):
    """The proposals of one sequence for a round, in the order of the window's rows. ``tree``: the parent row of every row of that window, the
    pending token's included (`Window.parents`), () for a line. A drafter gives trees only to a target that takes them (`takes_trees`)."""

    def __init__(self, tokens=(), tree=()):
        super().__init__(tokens)
        self.tree = tuple(tree)


def likeliest(draft):
    """The tokens of a draft that follow each other from the pending token on: all of a line, the leading path of a tree."""
    tree = getattr(draft, "tree", ())
    return list(draft[:Window.of((0, *draft), tree).line - 1]) if tree else list(draft)


def trees_of(drafts):
    """The keyword arguments with which a target verifies these drafts: nothing for lines, so that a target without trees needs to know of none."""
    trees = [getattr(draft, "tree", ()) for draft in drafts]
    return {"trees": trees} if any(trees) else {}


@dataclass(frozen=True)
class Node:
    """One guess of a draft tree: the chance that the target's text reaches it, the guess it continues (-1: the pending token), its place."""

    reach: float
    parent: int
    depth: int
    token: int
    rank: int                              # 0: the likeliest continuation of its parent


@dataclass(frozen=True)
class Candidates:
    """What a drafter offers for its guesses, whatever its method: `tokens[d]` are the candidates of guess d, and `scores[d][p]` the drafter's scores
    for them when candidate p of guess d - 1 stands in front (`scores[0][0]`: behind the pending token). An empty `scores[d][p]` says that nothing is
    known behind that candidate. A block drafter fills the whole table. One that drafts token after token, as an MTP block does, knows what follows its
    likeliest path, and its other candidates are leaves. ``shares``: the scores are chances already, of which some may belong to tokens not listed."""

    tokens: Sequence[Sequence[int]]
    scores: Sequence[Sequence[Sequence[float]]]
    shares: bool = False

    def nodes(self, most: int, temperature: float = 1.0, side_depth: int | None = None) -> list[Node]:
        return best_first(self, most, temperature, side_depth)


def best_first(candidates: Candidates, most: int, temperature: float = 1.0, side_depth: int | None = None, grow: int | None = None) -> list[Node]:
    """The first `most` nodes of the draft tree, one rule for every drafter and GPU (native/host/draft_tree.h: grow, nodes_of; DDTree, arXiv:2604.12989; B-Line's
    df_tree is the same walk on the card). The tree grows best first by the chances of the scores over `temperature`, so every prefix is the best tree of
    its size by them. It has `grow` nodes before `side_depth` takes any away (default: `most`, or one a guess if that is more). `reach` is the drafter's own chance, without the temperature. Nodes off the likeliest path stay in front of `side_depth`, and what
    stands behind a node that falls away falls with it."""
    deepest = len(candidates.tokens)
    size = max(most, deepest) if grow is None else grow
    grown: list[tuple[float, float, int, int, int, int]] = []          # logarithms of the chances with and without the temperature, parent, depth, candidate, rank
    frontier: list[tuple[float, int, int]] = []
    steps: dict[int, tuple[list[int], list[float], list[float]]] = {}

    def logs(scores, temperature):
        """The logarithms of the chances of the candidates at a temperature. Chances given as such keep what belongs to tokens not listed."""
        kept = sum(scores) if candidates.shares else 1.0
        scores = [math.log(score) if score > 0 else -math.inf for score in scores] if candidates.shares else scores
        scores = [score / temperature for score in scores]
        top = max(scores)
        if top == -math.inf:
            return scores
        total = top + math.log(sum(math.exp(score - top) for score in scores)) - math.log(kept)
        return [score - total for score in scores]

    def expand(node):
        depth, before = (grown[node][3] + 1, grown[node][4]) if node >= 0 else (0, 0)
        if depth < deepest and (scores := list(candidates.scores[depth][before])) and all(map(math.isfinite, scores)):
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            steps[node] = order, logs(scores, temperature), logs(scores, 1.0)
            offer(node, 0)

    def offer(node, rank):
        order, chance, _ = steps[node]
        if rank < len(order):
            heapq.heappush(frontier, (-((grown[node][0] if node >= 0 else 0.0) + chance[order[rank]]), node, rank))

    expand(-1)
    while frontier and len(grown) < size:
        value, parent, rank = heapq.heappop(frontier)
        order, _, plain = steps[parent]
        depth = grown[parent][3] + 1 if parent >= 0 else 0
        grown.append((-value, (grown[parent][1] if parent >= 0 else 0.0) + plain[order[rank]], parent, depth, order[rank], rank))
        offer(parent, rank + 1)
        expand(len(grown) - 1)

    return kept_nodes([(belief, parent, int(candidates.tokens[depth][candidate])) for _, belief, parent, depth, candidate, _ in grown], most, side_depth)


def kept_nodes(grown, most, side_depth):
    """The first `most` of a grown tree's nodes (logarithm of the drafter's chance, parent, token) that `side_depth` allows (native: nodes_of)."""
    nodes, place, main, depths, ranks = [], {-1: -1}, {-1}, {-1: -1}, {}
    for number, (belief, parent, token) in enumerate(grown):
        if len(nodes) == most:
            break
        depth = depths[number] = depths[parent] + 1
        rank = ranks[parent] = ranks.get(parent, -1) + 1
        if parent in main and rank == 0:
            main.add(number)
        if parent in place and (side_depth is None or depth < side_depth or number in main):
            place[number] = len(nodes)
            nodes.append(Node(math.exp(belief) if math.isfinite(belief) else 0.0, place[parent], depth, token, rank))
    return nodes


def tree_side_depth(start: int, rows: int, longest: int, dense_limit: int, index_ratio: int) -> int:
    """A target with ``takes_trees`` has this as a method of its first three arguments: how deep rows off the likeliest path may stand in a window at ``start`` of
    up to ``rows`` rows, verified with others of which the longest starts at ``longest``. -1: anywhere; 0: nowhere, the window has to be a line."""
    del longest                     # native targets choose kernels by it
    depth = side_depth(start, rows - 1, dense_limit, index_ratio)
    return -1 if depth is None else depth


def side_depth(position: int, most: int, dense_limit: int, index_ratio: int) -> int | None:
    """How deep rows off the likeliest path may stand in a window at `position` of up to `most` guesses. Past the dense limit a row's attention selects blocks of
    the index, and a block that ends behind the pending token has the key of the likeliest path: other rows stay in front of its last position."""
    return None if position + most + 1 <= dense_limit else (-position - 2) % index_ratio


def tree_tokens(nodes: Sequence[Node], most: int) -> list[float]:
    """The tokens expected of a round that verifies the first 0 .. most nodes: a curve for `SharedWidth`."""
    out = [1.0]
    for k in range(most):
        out.append(out[-1] + (nodes[k].reach if k < len(nodes) else 0.0))
    return out


def exactly(nodes: Sequence[Node], count: int, line: Sequence[int]) -> list[Node]:
    """The first `count` nodes. Where a tree has fewer, its likeliest path goes on with the tokens of `line`, the drafter's likeliest continuation: sequences
    verified together have windows of one width."""
    nodes = list(nodes[:count])
    last = -1
    for index, node in enumerate(nodes):
        if node.parent == last and node.rank == 0:
            last = index
    while len(nodes) < count:
        depth = nodes[last].depth + 1 if last >= 0 else 0
        nodes.append(Node(0.0, last, depth, int(line[depth]), 0))
        last = len(nodes) - 1
    return nodes


class SharedWidth:
    """The one width that sequences verified together take: the most expected tokens per unit of a round's cost.

    A curve is a method's own estimate for one sequence: curve[k] tokens committed when k proposals are verified. ``cost(sequences,
    rows, drafted)`` is the backend's. Not drafting is a width like the others, priced before the draft from the curves of earlier rounds,
    and tried again every ``PROBE`` rounds because the text changes. ``fixed`` proposals, where a profile asks for them, replace the
    choice; so without a cost there is no rule, and a round then takes what its method proposes."""

    PROBE = 64
    KEEP = 0.8          # of a remembered curve, when a new one arrives

    def __init__(self, cost, may_skip=True, fixed=0):
        self.cost, self.may_skip, self.fixed, self.skipped = cost, may_skip, fixed, 0

    def record(self):
        """For reports: how a round of several sequences gets its width."""
        return f"{self.fixed} drafts, as the profile asks" if self.fixed else "by measured costs" + (", or no draft" if self.may_skip else "")

    def _best(self, curves, most):
        pick, best = 1, -1.0
        for k in range(1, most + 1):
            rate = sum(curve[min(k, len(curve) - 1)] for curve in curves) / self.cost(len(curves), k + 1, True)
            if rate > best:
                pick, best = k, rate
        return pick, best

    def width(self, curves, most):
        """Proposals a sequence, once the drafts are made."""
        if self.fixed:
            return min(self.fixed, most)
        return self._best(curves, most)[0]

    def drafts(self, curves, most):
        """Whether to draft at all. ``curves``: what each sequence remembers, None for one that has not drafted yet."""
        if self.fixed or not self.may_skip or any(curve is None for curve in curves) or self.skipped >= self.PROBE:
            self.skipped = 0
            return True
        plain = len(curves) / self.cost(len(curves), 1, False)
        if self._best(curves, most)[1] > plain:
            self.skipped = 0
            return True
        self.skipped += 1
        return False

    def plan(self, curves, most):
        """The width of a method that has no estimate of its own for the coming draft; 0: no draft."""
        return self.width(curves, most) if most > 0 and self.drafts(curves, most) else 0

    @classmethod
    def remember(cls, old, new):
        if old is None or len(old) != len(new):
            return list(new)
        return [cls.KEEP * a + (1 - cls.KEEP) * b for a, b in zip(old, new)]


class Acceptance:
    """How often each draft position of one sequence is accepted, for methods without a confidence. A new one starts from ``prior``."""

    DECAY, WEIGHT, FIRST = 0.95, 4.0, 0.7       # of old rounds; of the prior, in rounds; the chance before any round

    def __init__(self, depth, prior=None):
        self.chance = list(prior.chances()) if prior is not None else [self.FIRST] * depth
        self.passed, self.reached = [0.0] * depth, [0.0] * depth

    def chances(self):
        return [(a + self.WEIGHT * p) / (r + self.WEIGHT) for a, r, p in zip(self.passed, self.reached, self.chance)]

    def curve(self):
        tokens, survival = [1.0], 1.0
        for chance in self.chances():
            survival *= chance
            tokens.append(tokens[-1] + survival)
        return tokens

    def observe(self, drafted, accepted):
        for j in range(min(drafted, accepted + 1, len(self.chance))):
            self.passed[j] = self.DECAY * self.passed[j] + (j < accepted)
            self.reached[j] = self.DECAY * self.reached[j] + 1


def measured_width(cost, resident, may_skip=True, fixed=0):
    """The rule for rounds of several sequences, on every backend and placement: `SharedWidth` by what the engine measured. None where nothing was
    measured or experts are in RAM: such rounds cost something else."""
    return SharedWidth(cost, may_skip, fixed) if resident and cost is not None else None


MIN_WINDOW = 3                     # proposals of the round that `round_worth` prices
FIRST_PRIOR = 0.75                 # chance assumed for each of the first proposals before a round has tested it
NEVER = 1000.0                     # tokens that no round earns
KEPT_BLOCKS = 4                    # a draft that its text has left behind by so many times its length says nothing more


@dataclass
class ProposalTuning:
    """The settings of windows and trees, with one default for every method, GPU and placement."""

    prior_pct: int = 100           # prior of a deeper proposal, as a share of the one before it
    decay_pm: int = 970            # per-round decay of the acceptance statistics
    weight_x10: int = 20           # weight of the prior against the statistics
    row_cost_pm: int = 77          # cost of a verify row beyond the fourth, per mille of a four-row round
    quad_pm: int = 4               # its quadratic term
    margin_pm: int = 0             # a deeper window must beat the best by this margin
    confidence: bool = True        # use the drafter's confidence
    lowest: int = 1                # fewest proposals a round may verify when the confidence is used
    trust: bool = True
    trust_weight: int = 10
    tree: bool = True              # speculative.draft_tree: windows are best-first draft trees where drafter and verifier can; False: lines
    # The temperature of the chances that decide which nodes a tree grows (proposals.best_first): above 1 more breadth, less depth.
    tree_temperature: float = 1.5
    # With measured `WindowPolicy.costs`: what a four-row round, its draft included, must earn, in tokens, as a line or as a tree. Every card and placement thus
    # prices its time by its own rounds, with the same settings. `time_price`, in tokens per second, overrides both.
    round_worth: float = 3.3
    time_price: float | None = None
    fixed_rows: int = 0            # speculative.verify_width: rows of every round, as a line or as a tree; 0: chosen round by round

    @property
    def grown_at(self) -> float:
        """The temperature at which a card grows a draft tree beside every draft; 0: it grows none."""
        return self.tree_temperature if self.tree else 0.0

    def priced(self, round_ms) -> tuple:
        """The costs a `WindowPolicy` gets: the measured ones, or none where the profile says itself what a row costs (the rate rule)."""
        usual = ProposalTuning
        return tuple(round_ms or ()) if (self.row_cost_pm, self.quad_pm) == (usual.row_cost_pm, usual.quad_pm) else ()

    @classmethod
    def read(cls, overrides, tree=True, rows=0, **more):
        """From a profile's dev_overrides: the same names and defaults for every method and GPU. ``tree`` and ``rows``: of its `WindowRequest`."""
        names = {"prior_pct": "window_prior_pct", "decay_pm": "window_decay_pm", "weight_x10": "window_weight_x10",
                 "row_cost_pm": "window_row_cost_pm", "quad_pm": "window_quad_pm", "margin_pm": "window_margin_pm",
                 "lowest": "window_lowest", "trust_weight": "window_trust_weight", "time_price": "window_time_price"}
        flags = {"confidence": "window_confidence", "trust": "window_trust"}
        settings = {key: overrides[name] for key, name in names.items() if name in overrides}
        settings.update({key: bool(overrides[name]) for key, name in flags.items() if name in overrides})
        if "draft_tree_temp" in overrides:          # tenths
            settings["tree_temperature"] = overrides["draft_tree_temp"] * 0.1
        return cls(tree=bool(tree), fixed_rows=int(rows), **settings, **more)


ADAPTIVE = "adaptive"


@dataclass(frozen=True)
class WindowRequest:
    """What a profile asks of the windows of any drafter: three settings, none of which changes another."""

    depth: int                     # speculative.max_tokens: the guesses that a round drafts and verifies at most
    tree: bool                     # speculative.draft_tree: their structure, a draft tree or a line
    rows: int = 0                  # speculative.verify_width: rows of every round, the pending token's included; 0: chosen round by round

    @classmethod
    def of(cls, settings, *, branches, usual, most, drafter):
        """From ``speculative``. ``branches``: whether the drafter offers several candidates for a guess. ``usual`` and ``most``: its guesses where the
        profile names none, and at most. What a profile asks for is done or refused, by name."""
        depth, width, adaptive = settings.get("max_tokens"), settings.get("verify_width"), settings.get("adaptive_depth")
        if depth is not None and (type(depth) is not int or not 1 <= depth <= most):
            raise ValueError(f"{drafter} takes speculative.max_tokens between 1 and {most}")
        if adaptive is not None and not isinstance(adaptive, bool):
            raise ValueError("speculative.adaptive_depth must be true or false")
        rows = 0 if width in (None, ADAPTIVE) else width
        limit = (depth or most) + 1
        if rows and (type(rows) is not int or not 2 <= rows <= limit):
            raise ValueError(f"speculative.verify_width must be {ADAPTIVE} or a number of rows from 2 to {limit}: {drafter} proposes up to {limit - 1} tokens"
                             f"{' (speculative.max_tokens)' if depth else ''}, and a round has one row more")
        if rows and adaptive:
            raise ValueError("speculative.verify_width fixes the rows of a round, and speculative.adaptive_depth: true lets the engine choose them")
        depth = depth or max(min(usual, most), rows - 1)
        if adaptive is False and not rows:          # every round has all its guesses
            if width == ADAPTIVE:
                raise ValueError("speculative.verify_width: adaptive and speculative.adaptive_depth: false contradict each other")
            rows = depth + 1
        return cls(depth, asks_for_trees(settings, branches, drafter), rows)


def asks_for_trees(settings, branches, drafter):
    """``speculative.draft_tree`` for a drafter that offers several candidates for a guess (``branches``) or one: trees are the default wherever the
    drafter can, and what a profile asks for is done or refused."""
    tree = settings.get("draft_tree")
    if tree is not None and not isinstance(tree, bool):
        raise ValueError("speculative.draft_tree must be true or false")
    if tree and not branches:
        raise ValueError(f"speculative.draft_tree: {drafter} offers one candidate for a guess, so there is no tree to verify")
    return branches and tree is not False


@dataclass
class _Block:
    anchor: int                    # history index of the pending token the block follows
    count: int
    proposals: list[int]
    share: list[float]             # index j = proposal j (1-based)
    matched: int = 0


@dataclass
class WindowPolicy:
    """The width of one sequence's windows, or the size of its trees. It knows no method: a drafter gives it guesses and, if it has one, a confidence."""

    tuning: ProposalTuning = field(default_factory=ProposalTuning)
    reached: list[float] = field(default_factory=lambda: [0.0])          # by the number of a proposal, as far as any was drafted
    passed: list[float] = field(default_factory=lambda: [0.0])
    expected: float = 0.0
    observed: float = 0.0
    blocks: list[_Block] = field(default_factory=list)
    costs: tuple = ()              # this placement's milliseconds of a round of 1, 2, .. rows (`ExternalVerification.costs`)

    def forget(self):
        """A new sequence or a rewound history: the open blocks no longer describe the text."""
        self.blocks.clear()

    def window(self, most: int, share=None) -> int:
        """How many of `most` proposals to verify. `share[j - 1]` is the drafter's confidence in proposal j (or None)."""
        t = self.tuning
        if t.fixed_rows:
            return min(most, t.fixed_rows - 1)
        confident = share is not None and t.confidence
        lowest = min(max(t.lowest, 1), MIN_WINDOW) if confident else MIN_WINDOW
        if self.costs and confident:
            # Worth of k guesses: the tokens expected, less what the round's time would earn elsewhere. The rate rule below
            # over-verifies unsure rounds, whose fixed cost is spent again either way.
            price = self._time_price()
            expected = self.expected_tokens(min(most, len(self.costs) - 1), share)
            return max(range(1, len(expected)), key=lambda k: expected[k] - price * self.costs[k], default=most)
        if most <= lowest:
            return most
        deeper, weight = t.prior_pct * 0.01, t.weight_x10 * 0.1
        trust = self.trust()
        row_cost, row_quad = t.row_cost_pm * 0.001, t.quad_pm * 0.001
        margin = 1 + t.margin_pm * 0.001
        survival, tokens, best, previous, pick = 1.0, 1.0, 0.0, FIRST_PRIOR, lowest
        for j in range(1, most + 1):
            prior = FIRST_PRIOR if j <= MIN_WINDOW else previous * deeper
            if confident:
                value = share[j - 1]
                chance = min(max(float(value) * trust, 0.0), 1.0) if math.isfinite(value) else 0.0
            else:
                chance = self._seen(j, weight, prior)
            previous = chance
            survival *= chance
            tokens += survival
            if j < lowest:
                continue
            n = j - MIN_WINDOW                     # rows beyond (or, below zero, short of) the four-row window
            rate = tokens / (1 + row_cost * n + row_quad * n * (n - 1) if n >= 0 else 1 + row_cost * n)
            if rate > best * margin:
                best, pick = rate, j
        return pick

    @property
    def branches(self) -> bool:
        """Whether this sequence's windows may be trees. How many rows they have is another question (`kept`)."""
        return self.tuning.tree

    def kept(self, nodes, most: int, share=None) -> list:
        """The nodes of a best-first tree that its round verifies. A node is worth the chance that the target's text reaches it, a tree the sum of its
        nodes; together they must earn the time of a round as wide, by the priced rule of `window`. Depth and breadth compete for the same rows. Where
        nobody measured such rounds, as with experts in RAM, the tree has as many nodes as the line rule takes guesses; and where the profile fixes the
        rows, those that the target's text most likely reaches fill them."""
        nodes, t = nodes[:most], self.tuning
        return self.paid(nodes) if self.costs and t.confidence and not t.fixed_rows else nodes[:self.window(most, share)]

    def paid(self, nodes) -> list:
        """The first of a tree's nodes that earn the time of their round (native/host/draft_tree.h: paid)."""
        price = self._time_price()
        value, best, pick = 1.0, -math.inf, 0
        for count, node in enumerate(nodes[:len(self.costs) - 1], 1):
            value += node.reach
            if value - price * self.costs[count] > best:
                best, pick = value - price * self.costs[count], count
        return nodes[:pick]

    def _seen(self, j, weight, prior) -> float:
        """The chance of proposal j by the rounds so far."""
        reached, passed = (self.reached[j], self.passed[j]) if j < len(self.reached) else (0.0, 0.0)
        return (passed + weight * prior) / (reached + weight)

    def trust(self) -> float:
        judged = float(self.tuning.trust_weight)
        return (self.observed + judged) / (self.expected + judged) if self.tuning.trust else 1.0

    def row_worth(self, most: int):
        """For a program that applies the priced rule of `window` itself, before the host has read the confidences: what 0..most
        proposals have to earn, in tokens. A width that the profile fixes is a price too: every other one costs more than a round can earn. So a card
        needs no second rule for it, for lines or trees. None where the statistics of earlier rounds decide."""
        t = self.tuning
        if t.fixed_rows and most >= 1:
            return [NEVER] * min(most, t.fixed_rows - 1) + [0.0]
        if not self.costs or not t.confidence:
            return None
        most = min(most, len(self.costs) - 1)
        price = self._time_price()
        return [price * cost for cost in self.costs[:most + 1]] if most >= 1 else None

    def _time_price(self) -> float:
        t = self.tuning
        usual = self.costs[min(MIN_WINDOW, len(self.costs) - 1)]
        return t.round_worth / usual if t.time_price is None else t.time_price * 0.001

    def expected_tokens(self, most: int, share) -> list[float]:
        """Expected tokens a round commits when it verifies k = 0..most proposals (index k), from the drafter's confidence
        corrected by the trust factor (or, without a confidence, the acceptance statistics)."""
        t = self.tuning
        confident = share is not None and t.confidence
        deeper, weight = t.prior_pct * 0.01, t.weight_x10 * 0.1
        trust = self.trust()
        survival, tokens, previous, out = 1.0, 1.0, FIRST_PRIOR, [1.0]
        for j in range(1, most + 1):
            prior = FIRST_PRIOR if j <= MIN_WINDOW else previous * deeper
            if confident:
                value = share[j - 1]
                chance = min(max(float(value) * trust, 0.0), 1.0) if math.isfinite(value) else 0.0
            else:
                chance = self._seen(j, weight, prior)
            previous = chance
            survival *= chance
            tokens += survival
            out.append(tokens)
        return out

    def observe(self, drafted: int, accepted: int):
        decay = self.tuning.decay_pm * 0.001
        for counts in (self.reached, self.passed):
            counts.extend([0.0] * (drafted + 1 - len(counts)))
        for j in range(1, len(self.reached)):
            self.reached[j] *= decay
            self.passed[j] *= decay
        for j in range(1, min(drafted, accepted + 1) + 1):
            self.reached[j] += 1
            if j <= accepted:
                self.passed[j] += 1

    def open_block(self, anchor: int, proposals, share):
        """Record the block drafted for the pending token at history index `anchor` (`share[j - 1]` = confidence of j)."""
        self.blocks.append(_Block(anchor, len(proposals), list(proposals), [math.nan, *(share or [math.nan] * len(proposals))]))

    def settle(self, history, pending: int):
        """Settle the open blocks against the committed text. `history` holds the committed tokens (indices below
        len(history)); `pending` is the token at index len(history). A proposal j of a block that follows the pending token at
        history index a is right when the sequence's token at index a + j is that token, the proposals before it being right
        too, which is what a verifier would have accepted had it checked the proposal."""
        known = len(history)
        keep = []
        for b in self.blocks:
            while b.matched < b.count and b.anchor + b.matched + 1 <= known:
                index = b.anchor + b.matched + 1
                if (history[index] if index < known else pending) != b.proposals[b.matched]:
                    break
                b.matched += 1
            settled = b.matched == b.count or b.anchor + b.matched + 1 <= known or known - b.anchor > KEPT_BLOCKS * b.count
            if not settled:
                keep.append(b)
                continue
            self.expected *= 0.98
            self.observed *= 0.98
            for j in range(1, min(b.count, b.matched + 1) + 1):
                if not math.isfinite(b.share[j]):
                    continue
                self.expected += b.share[j]
                self.observed += 1.0 if j <= b.matched else 0.0
            self.observe(b.count, b.matched)
        self.blocks = keep


@dataclass
class Offer:
    """What a drafter offers one sequence for its next round. ``line``: its likeliest guesses, in order. ``chances``: its confidence in each, given those in
    front, or None. ``branches``: something with `Candidates.nodes` (candidates, or a tree that a card has grown already), None where there is one
    candidate a guess. ``width``: the guesses that the drafter's card has chosen already, as a line and by the shared rule."""

    line: Sequence[int]
    chances: Sequence[float] | None = None
    branches: Any = None
    width: int | None = None


class ProposalStrategy:
    """Makes the windows of a round from the offers of its sequences. ``tuning``: the profile's settings. ``verifier``: the target, or its stages
    together. ``shared``: the rule for the one width of several sequences (`SharedWidth`), or None where nobody measured what their rounds cost:
    then they take the mean of what each would take alone."""

    def __init__(self, tuning=None, verifier=None, shared=None):
        self.tuning, self.shared = tuning or ProposalTuning(), shared
        self.verifier = verifier

    @property
    def verifier(self):
        return self._verifier

    @verifier.setter
    def verifier(self, target):
        self._verifier = target
        widest = self.tree_rows
        if widest and self.tuning.fixed_rows > widest and not self.tree_refusal:
            raise ValueError(f"speculative.verify_width: {self.tuning.fixed_rows} is more than the {widest} rows of the widest draft tree that this target "
                             "verifies; set a smaller width, or draft_tree: false for lines")

    @property
    def tree_rows(self) -> int:
        """Rows of the widest tree that the target verifies; 0: it names no limit."""
        return int(getattr(self._verifier, "tree_rows", 0) or 0)

    def policy(self, round_ms=()):
        """A sequence's own policy. ``round_ms``: what rounds of 1, 2, .. rows cost there, their draft included, if measured."""
        return WindowPolicy(self.tuning, costs=self.tuning.priced(round_ms))

    @property
    def tree_refusal(self) -> str:
        """Why windows are lines, or ""."""
        if not self.tuning.tree:
            return "as configured"
        if getattr(self.verifier, "takes_trees", False):
            return ""
        told = getattr(self.verifier, "tree_refusal", None)
        return "FALLBACK, the target takes no draft trees" + (f": {told()}" if told is not None else "")

    def describe(self) -> dict:
        """For reports: what the windows are, and who chooses their rows."""
        t = self.tuning
        fixed = f"{t.fixed_rows} rows, as the profile asks" if t.fixed_rows else ""
        return {"one sequence": fixed or ("by the drafter's confidence" if t.confidence else "by what earlier rounds accepted"),
                "shared rounds": fixed or (self.shared.record() if self.shared is not None else "the mean of what each sequence would take alone"),
                "windows": f"lines, {reason}" if (reason := self.tree_refusal) else "draft trees"}

    def side_depth(self, start, rows, longest):
        depth = self.verifier.tree_side_depth(start, rows, longest)
        return None if depth < 0 else depth

    def _rule(self, sequences, together):
        if self.shared is None or not (together or len(sequences) > 1):
            return None
        if self.tuning.fixed_rows:
            self.shared.fixed = self.tuning.fixed_rows - 1
        return self.shared

    def drafts(self, sequences, count, together=False):
        """Whether these sequences should draft at all this round."""
        rule = self._rule(sequences, together)
        # Rounds that overlap go on beside each other: one without a draft would be another kind of step.
        return rule is None or together or rule.drafts([sequence.curve for sequence in sequences], count)

    def propose(self, sequences, offers, pending, count, *, most=None, together=False):
        """A `Draft` for each sequence, all of one length of at most ``count``. A sequence has ``history`` (the text in front of its pending token),
        ``policy`` and ``curve``. ``most``: the guesses of the widest window, by which a verifier chooses kernels. ``together``: more sequences
        than these share the target's time, as in rounds that overlap."""
        if self.tree_rows and not self.tree_refusal and any(offer.branches is not None for offer in offers):
            count = min(count, self.tree_rows - 1)
        starts = [len(sequence.history) for sequence in sequences]
        trees = [self.nodes(sequence.policy, offer, start, max(starts), count, most) for sequence, offer, start in zip(sequences, offers, starts, strict=True)]
        rule, curves = self._rule(sequences, together), []
        for sequence, offer, start, nodes in zip(sequences, offers, starts, trees):
            if rule is not None:
                curves.append(sequence.policy.expected_tokens(count, offer.chances) if nodes is None else tree_tokens(nodes, count))
                sequence.curve = rule.remember(sequence.curve, curves[-1])
            sequence.policy.open_block(start, offer.line[:count], offer.chances and offer.chances[:count])
        if rule is not None:
            width = rule.width(curves, count)
        else:
            alone = [len(sequence.policy.kept(nodes, count, offer.chances)) if nodes is not None else
                     offer.width if offer.width is not None else sequence.policy.window(count, offer.chances)
                     for sequence, offer, nodes in zip(sequences, offers, trees)]
            width = max(1, min(count, int(round(sum(alone) / len(alone)))))
        drafts = []
        for offer, nodes, token in zip(offers, trees, pending, strict=True):
            window = Window.chain(token, offer.line[:width]) if nodes is None else Window.grown(token, exactly(nodes, width, offer.line))
            drafts.append(Draft(window.tokens[1:], window.tree))
        return drafts

    def nodes(self, policy, offer, start, longest, count, most=None):
        """The best-first tree of an offer, of at most ``count`` nodes, or None where the window is a line."""
        if offer.branches is None or not policy.branches or self.tree_refusal:
            return None
        nodes = offer.branches.nodes(count, policy.tuning.tree_temperature, self.side_depth(start, (most or count) + 1, longest))
        if not nodes:               # a line in its place would hide that the drafter does not do what the profile asks
            raise RuntimeError("the drafter offered branches without a draft tree")
        return nodes


class DraftedText:
    """What `CandidateDrafter` keeps for a sequence: its text, its policy, and the tokens it expects by width (`SharedWidth`)."""

    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.history, self.curve = [], None
        self.policy = WindowPolicy(self.policy.tuning, costs=self.policy.costs)     # widths select kernels: nothing of an earlier request (D020)

    def resume(self, text):
        """The sequence goes on behind `text`, of which the drafter has no context."""
        self.reset()
        self.history = list(text)


class CandidateDrafter:
    """A `shifter.recipes.drafting.Drafter` that says what may come next and leaves the windows to the strategy. A subclass has ``method``, ``needs`` and
    `offer`, and keeps what its model needs in step by `extend`, `commit` and `reset`."""

    concurrent = False
    SEQUENCE = DraftedText

    def __init__(self, slots, depth, strategy, round_ms=()):
        self.depth, self.strategy = int(depth), strategy
        self.sequences = [self.SEQUENCE(strategy.policy(round_ms)) for _ in range(slots)]
        self.statistics = {"drafted": 0, "rounds": 0, "accepted": 0, "draft_calls": 0, "tree_rounds": 0}

    @property
    def verifier(self):
        """The target of the windows: `StagedVerification` sets it to the stages together."""
        return self.strategy.verifier

    @verifier.setter
    def verifier(self, target):
        self.strategy.verifier = target

    def offer(self, slots, pending, count) -> list[Offer]:
        """An `Offer` of up to ``count`` guesses behind the pending token of each sequence."""
        raise NotImplementedError

    def share(self, rule):
        """Take the width of rounds of several sequences from `rule`, a `SharedWidth` with the costs of the target."""
        self.strategy.shared = rule

    def draft_batch(self, slots, pending, count, overlapped=False):
        if not 0 <= count <= self.depth:
            raise ValueError(f"{self.method} drafts up to {self.depth} tokens")
        sequences, pending = [self.sequences[slot] for slot in slots], [int(token) for token in pending]
        if not count or not self.strategy.drafts(sequences, count, overlapped):
            return [Draft() for _ in slots]         # what the drafter keeps catches up when drafting resumes
        for sequence, token in zip(sequences, pending, strict=True):
            sequence.policy.settle(sequence.history, token)
        drafts = self.strategy.propose(sequences, self.offer(slots, pending, count), pending, count, most=self.depth, together=overlapped)
        self.statistics["draft_calls"] += 1
        self.statistics["drafted"] += sum(map(len, drafts))
        self.statistics["tree_rounds"] += sum(bool(draft.tree) for draft in drafts)
        return drafts

    def extend(self, slot, tokens, start):
        sequence = self.sequences[slot]
        if start == 0:
            sequence.reset()
        if start != len(sequence.history):
            raise ValueError("the drafter's history must follow the processed tokens")
        sequence.history.extend(int(token) for token in tokens)

    def commit(self, slot, tokens):
        self.sequences[slot].history.extend(int(token) for token in tokens)
        self.statistics["rounds"] += 1
        self.statistics["accepted"] += max(len(tokens) - 1, 0)

    def reset(self, slot):
        self.sequences[slot].reset()

    def save(self, slot):
        return DrafterState(tuple(self.sequences[slot].history))

    def resume(self, slot, state):
        """The target was restored to the checkpoint that holds `state` (`recipes.contracts.SequenceCheckpoint`)."""
        self.reset(slot)
        self.sequences[slot].resume(state.text)

    def described(self):
        """For reports: what drafts, and how its windows are made."""
        return {**(getattr(self, "record", None) or {}), **self.strategy.describe()}

    def close(self):
        self.sequences = []
