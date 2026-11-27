"""Pure-Python AgentRank v2 and conserved, deduplicated outcome attribution."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isfinite, log1p


@dataclass(frozen=True)
class Receipt:
    id: str
    source: str
    target: str
    domain: str
    time: float
    positive: float = 0.
    negative: float = 0.
    verified_by: str | None = None

    def __post_init__(self):
        if (not all((self.id,self.source,self.target,self.domain)) or not isfinite(self.time)
                or not 0 <= self.positive <= 1 or not 0 <= self.negative <= 1 or self.positive+self.negative <= 0):
            raise ValueError("Invalid outcome receipt")


@dataclass(frozen=True)
class Ranking:
    scores: dict[str, dict[str, float]]
    anchors: dict[str, dict[str, float]]
    iterations: int
    residual: float
    conductance: dict[str, float]

    def route(self, domain, eligible, affinity=None, *, require_domain_anchor=False):
        """Rank host-qualified candidates in `domain`.

        Cross-domain coupling (beta > 0) transfers non-zero mass from source domains;
        callers must pass domain-qualified `eligible` candidates or set
        `require_domain_anchor=True` to restrict selection to nodes with verified
        positive anchor mass in `domain`.
        """
        affinity = affinity or {}
        if any(not -1 <= v <= 1 for v in affinity.values()):
            raise ValueError("Local affinity must be in [-1, 1]")
        scores = self.scores[domain]
        choices = sorted(set(eligible) & set(scores))
        if require_domain_anchor:
            anchors = self.anchors[domain]
            choices = [node for node in choices if anchors.get(node, 0.) > 0.]
        if not choices:
            raise ValueError("No eligible collaborator")
        return max(choices, key=lambda node: scores[node]*(1+affinity.get(node,0.)))


class AgentRankV2:
    HALF_LIFE = {"Personal Ontology":12., "Agent":5., "Skill":17., "Knowledge":36., "Artifact":9.}

    def __init__(self, *, damping=.85, coupling=.12, gamma=1.5, conductance_power=1.25):
        if (not 0 < damping < 1 or not 0 <= coupling <= 1 or not isfinite(gamma)
                or gamma < 0 or not isfinite(conductance_power) or conductance_power < 0):
            raise ValueError("Invalid AgentRank parameters")
        self.damping, self.coupling = damping, coupling
        self.gamma, self.power = gamma, conductance_power

    @staticmethod
    def _verified(receipt, trusted):
        return receipt.verified_by in trusted and receipt.verified_by not in (receipt.source,receipt.target)

    def _conductance(self, nodes, records):
        claims = {(r.source,r.target) for r,p,_,v in records if p and not v and r.source!=r.target}
        graph = defaultdict(set)
        for a,b in claims:
            if (b,a) in claims:
                graph[a].add(b)
        group, sizes = {}, {}
        for node in nodes:
            if node in group:
                continue
            stack = [node]
            group[node] = node
            size = 0
            while stack:
                current = stack.pop()
                size += 1
                for neighbor in graph[current]:
                    if neighbor not in group:
                        group[neighbor] = node
                        stack.append(neighbor)
            sizes[node] = size
        inside, outside = defaultdict(float), defaultdict(float)
        for row,p,_,verified in records:
            a,b = group[row.source],group[row.target]
            if a == b:
                inside[a] += p
            elif verified:
                outside[a] += p
                outside[b] += p
        result = {}
        for root,size in sizes.items():
            total = inside[root]+outside[root]
            result[root] = outside[root]/total if size >= 3 and total else 1.
        return group,result

    def solve(self, nodes, domains, receipts, *, now, trusted_verifiers, migration=None,
              tolerance=1e-10, max_iterations=10_000):
        """Compute a fixed point with one anchored mass unit per input domain."""
        ids = tuple(sorted(nodes))
        domains = tuple(domains)
        if (not ids or not domains or len(set(domains)) != len(domains) or not isfinite(now)
                or any(kind not in self.HALF_LIFE for kind in nodes.values())
                or not 0 < tolerance < 1 or max_iterations < 1):
            raise ValueError("Invalid rank graph configuration")
        position = {node:i for i,node in enumerate(ids)}
        domain_idx = {domain:i for i,domain in enumerate(domains)}
        if migration is not None:
            if any(src not in domain_idx or dst not in domain_idx or not isfinite(w) or w < 0
                   for (src,dst),w in migration.items()):
                raise ValueError("Invalid domain migration weights")
        mixing = []
        for src in domains:
            weights = [0. if src == dst else (1. if migration is None else migration.get((src,dst),0.))
                       for dst in domains]
            total = fsum(weights)
            mixing.append([x/total for x in weights] if total else [float(src==dst) for dst in domains])
        trusted = frozenset(trusted_verifiers)
        records, seen = [], {}
        for r in receipts:
            if r.id in seen:
                if seen[r.id] != r:
                    raise ValueError("Conflicting documents share a receipt ID")
                continue
            seen[r.id] = r
            if r.source not in nodes or r.target not in nodes or r.domain not in domain_idx or r.time > now:
                raise ValueError("Receipt references unknown or future evidence")
            decay = 2**(-(now-r.time)/self.HALF_LIFE[nodes[r.target]])
            records.append((r,r.positive*decay,r.negative*decay,self._verified(r,trusted)))
        groups, phi = self._conductance(ids, records)
        size = len(ids)
        anchors = [[0.]*size for _ in domains]
        edges = [defaultdict(lambda:[0.,0.]) for _ in domains]
        for row,p,n,verified in records:
            k, u, v = domain_idx[row.domain],position[row.source],position[row.target]
            pair = edges[k][u,v]
            pair[0] += p
            pair[1] += n
            if verified:
                anchors[k][v] += p
        transitions = []
        for domain, anchor, pairs in zip(domains, anchors, edges):
            mass = fsum(anchor)
            if mass <= 0:
                raise ValueError(f"No independently verified positive anchor in {domain}")
            anchor[:] = [v/mass for v in anchor]
            weighted = defaultdict(list)
            for (u,v),(p,n) in pairs.items():
                if p:
                    weight = ((1+p)/(2+p+n))**self.gamma*log1p(p)
                    weighted[u].append((v,weight))
            persisted = []
            for u in range(size):
                neighbors = weighted[u]
                outgoing = fsum(w for _,w in neighbors)
                g = groups[ids[u]]
                persisted.append([(v,w/outgoing*(phi[g]**self.power if groups[ids[v]]==g else 1.))
                                  for v,w in neighbors])
            transitions.append(persisted)

        def step(r):
            update = [[(1-self.damping)*value for value in a] for a in anchors]
            within = self.damping*(1-self.coupling)
            across = self.damping*self.coupling
            for k, outgoing in enumerate(transitions):
                missing = 0.
                for u, neighbors in enumerate(outgoing):
                    for v, w in neighbors:
                        update[k][v] += within*r[k][u]*w
                    missing += r[k][u]*max(0.,1-fsum(w for _,w in neighbors))
                for v, a in enumerate(anchors[k]):
                    update[k][v] += within*missing*a
                for j, w in enumerate(mixing[k]):
                    if w:
                        for v, x in enumerate(r[k]):
                            update[j][v] += across*w*x
            return update

        def distance(left,right):
            return fsum(abs(a-b) for x,y in zip(left,right) for a,b in zip(x,y))

        rank = anchors
        for iteration in range(1,max_iterations+1):
            updated = step(rank)
            if distance(updated,rank) <= tolerance:
                return Ranking(dict(zip(domains,(dict(zip(ids,row)) for row in updated))),
                               dict(zip(domains,(dict(zip(ids,row)) for row in anchors))),
                               iteration,distance(step(updated),updated),{node:phi[groups[node]] for node in ids})
            rank = updated
        raise RuntimeError("AgentRank did not converge within its iteration budget")


def settle_credit(receipt, *, verified):
    """Conserve per-outcome credit in basis points; unverified shares stay unassigned."""
    artifact = receipt["artifact"]
    allocations, totals = {}, defaultdict(int)
    for row in receipt["contributions"]:
        step, contributor, share = row["step"],row["contributor"],row["share_bps"]
        if not step or not contributor or type(share) is not int or not 0 <= share <= 10_000:
            raise ValueError("Invalid provenance allocation")
        key = (step,contributor)
        if allocations.setdefault(key,share) != share:
            raise ValueError("Conflicting duplicate provenance allocation")
    if fsum(allocations.values()) > 10_000:
        raise ValueError("Credit exceeds the outcome budget")
    for (step,contributor),share in allocations.items():
        if verified(artifact,step,contributor):
            totals[contributor] += share
    return {"artifact":artifact,"attributed_bps":dict(totals),"unassigned_bps":10_000-sum(totals.values())}
