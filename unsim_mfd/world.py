"""UNsim World with bathtub areas."""

import numpy as np

from ._unsim import World

from .analyzer import AnalyzerHybrid
from .area import Area


class WorldHybrid(World):
    """UNsim World in which links (LTM) and areas (bathtub model) are connected at nodes.

    Node coordinates are in meters.
    Do not pass a world with areas to ``unsim.unsim_diff.world_to_jax``: it would treat the area links as ordinary links.
    """

    def __init__(s, *args, **kwargs):
        super().__init__(*args, **kwargs)
        s.AREAS = []

    def addArea(s, name, lane_length, speed_density, **kwargs):
        """Add an area.

        See ``Area`` for the parameters.

        Returns
        -------
        Area
        """
        area = Area(s, name, lane_length, speed_density, **kwargs)
        s.AREAS.append(area)
        return area

    def finalize_scenario(s):
        super().finalize_scenario()
        s.analyzer = AnalyzerHybrid(s)

    def compile(s, *args, **kwargs):
        if s.AREAS:
            raise NotImplementedError("The JAX version does not support areas.")
        return super().compile(*args, **kwargs)

    def _duo_link_tt(s, t_seconds):
        link_tt = super()._duo_link_tt(t_seconds)
        for area in s.AREAS:
            for link in area.links:
                link_tt[link.id] = link.instantaneous_travel_time(t_seconds)
        return link_tt

    def _duo_shortest_trees(s, t_seconds, link_tt_arr=None):
        """Shortest paths on the routing graph: the links except the end links of the areas, then the pairs of the areas.

        The tree has indices of the edges of this graph, for ``_duo_route_matrices``.
        """
        if not s.AREAS:
            return super()._duo_shortest_trees(t_seconds, link_tt_arr)
        tt = s._duo_link_tt(t_seconds) if link_tt_arr is None else link_tt_arr
        toll = np.array([link.get_toll(t_seconds) for link in s.LINKS])
        end_links = {l.id for area in s.AREAS for l in area.links}
        base = np.array([l.id for l in s.LINKS if l.id not in end_links], dtype=int)
        start, end, cost = [s._duo_link_from_idx[base]], [s._duo_link_to_idx[base]], [(tt + toll)[base]]
        for area in s.AREAS:
            entry = np.array([area.entry_links[i].id for i, _ in area.pairs])
            exit = np.array([area.exit_links[j].id for _, j in area.pairs])
            length = np.array([l.length for l in area.entry_links])[[i for i, _ in area.pairs]]
            start.append(s._duo_link_from_idx[entry])
            end.append(s._duo_link_to_idx[exit])
            cost.append(np.array(list(area.pairs.values())) / length * tt[entry] + toll[entry] + tt[exit] + toll[exit])
        start, end, cost = (np.concatenate(x) for x in (start, end, cost))
        s._route_graph = base, start, end

        n_dests = len(s._destinations)
        dist = np.full((n_dests, len(s.NODES)), 1e15)
        dist[np.arange(n_dests), s._duo_dest_node_idxs] = 0.0
        tree = np.full(dist.shape, -1, dtype=np.int32)
        for d, pred in zip(dist, tree):
            while True:
                new = d[end] + cost
                improved = np.flatnonzero(new < d[start])
                if not improved.size:
                    break
                for e in improved:
                    if new[e] < d[start[e]]:
                        d[start[e]] = new[e]
                        pred[start[e]] = e
        return (tree, dist, cost) if s.ROUTE_CHOICE == "duo_logit" else tree

    def _duo_route_matrices(s, tree_arr, dist_arr, link_cost_arr):
        """Routing matrices of the nodes and ``split`` of the areas."""
        if not s.AREAS:
            return super()._duo_route_matrices(tree_arr, dist_arr, link_cost_arr)
        base, start, end = s._route_graph
        n_dests = len(s._destinations)
        prob = np.zeros((len(start), n_dests))  # share of each edge in the flow that leaves its start node
        for ni in np.unique(start):
            edges = np.flatnonzero(start == ni)
            if s.ROUTE_CHOICE == "duo_logit":
                via = link_cost_arr[edges][:, None] + dist_arr[:, end[edges]].T
                weights = np.exp(-(via - via.min(axis=0)) / s.LOGIT_TEMPERATURE)
                prob[edges] = weights / weights.sum(axis=0) * (s._duo_dest_node_idxs != ni)
            else:
                prob[edges] = edges[:, None] == tree_arr[:, ni]
        link_prob = np.zeros((len(s.LINKS), n_dests))
        link_prob[base] = prob[:len(base)]
        first = len(base)
        for area in s.AREAS:
            pair_prob = prob[first:first + len(area.pairs)]
            first += len(area.pairs)
            entry = np.array([area.entry_links[i].id for i, _ in area.pairs])
            np.add.at(link_prob, entry, pair_prob)
            total = link_prob[entry]
            area.split = np.where(total > 1e-12, pair_prob / np.where(total > 1e-12, total, 1.0), 0.0)
        return [link_prob[ids].T if ids else None for ids in s._duo_node_outlink_ids]
