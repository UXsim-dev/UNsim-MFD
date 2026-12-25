"""Analyzer of a world with areas: statistics of the areas, and network plots in which the areas are tubs."""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from ._unsim.analyzer import Analyzer


class AnalyzerHybrid(Analyzer):
    """UNsim Analyzer for ``WorldHybrid``.

    The end links of the areas are not ordinary links: they are left out of the link statistics and the network plots, and the vehicles in the areas are counted from the areas.

    ``network``, ``network_average`` and ``network_anim`` draw an area as a tub: a rectangle around its entry and exit nodes, filled from the bottom.
    The filled share of the height is the number of vehicles in the area (active trips and exit queues) over its jam accumulation L kappa, or over its largest number of vehicles if the speed-density relation has no ``kappa``.
    The color of the filling is the delay, on the color scale of the links of the plot.
    The other plots of ``Analyzer`` do not show the areas.
    """

    def _end_links(s):
        return [l for area in s.W.AREAS for l in area.links]

    def area_vehicles(s, area):
        """Vehicles in the area at each timestep: the active trips and the queues of all exits.

        Returns
        -------
        np.ndarray, (TSIZE,)
        """
        T = s.W.TSIZE
        return np.sum([l.cum_arrival[:T] for l in area.entry_links], axis=0) - np.sum([l.cum_departure[:T] for l in area.exit_links], axis=0)

    def basic_analysis(s):
        """As ``Analyzer.basic_analysis``, with the travel time in the areas from the vehicles in them, and the free-flow travel times of the routes through the areas."""
        super().basic_analysis()
        W, dt = s.W, s.W.DELTAT
        if not W.AREAS:
            return
        as_links = sum(max(l.cum_arrival[t] - l.cum_departure[t], 0) for l in s._end_links() for t in range(W.TSIZE))
        s.total_travel_time += (sum(s.area_vehicles(area).sum() for area in W.AREAS) - as_links) * dt
        if s.trip_completed > 0:
            s.average_travel_time = s.total_travel_time / s.trip_completed
        free_flow = s._free_flow_travel_times()
        s.average_delay = s.average_travel_time - sum(free_flow[orig, dest] * flow * (end - start) for orig, dest, start, end, flow in W.demand_info) / s.trip_all

    def _free_flow_travel_times(s):
        """Shortest free-flow travel time (s) of each (origin, destination) of the demand, over the links and the entry-exit pairs of the areas."""
        ends = set(s._end_links())
        edges = [(l.start_node, l.end_node, l.length / l.u) for l in s.W.LINKS if l not in ends]
        for area in s.W.AREAS:
            edges += [(area.entry_links[i].node, area.exit_links[j].node, length / area.V(0.0)) for (i, j), length in area.pairs.items()]
        index = {n: k for k, n in enumerate(s.W.NODES)}
        start, end = (np.array([index[e[k]] for e in edges]) for k in (0, 1))
        cost = np.array([e[2] for e in edges])[:, None]
        pairs = {(d[0], d[1]) for d in s.W.demand_info}
        dests = sorted({dest for _, dest in pairs})
        times = np.full((len(index), len(dests)), np.inf)
        times[[index[s.W.get_node(d)] for d in dests], range(len(dests))] = 0.0
        while True:
            shorter = times.copy()
            np.minimum.at(shorter, start, times[end] + cost)
            if np.array_equal(shorter, times):
                break
            times = shorter
        return {(orig, dest): times[index[s.W.get_node(orig)], dests.index(dest)] for orig, dest in pairs}

    def link_to_pandas(s):
        """As ``Analyzer.link_to_pandas``, without the end links of the areas."""
        df = super().link_to_pandas()
        return df[~df["link"].isin([l.name for l in s._end_links()])].reset_index(drop=True)

    def area_to_pandas(s):
        """Get area-level statistics as a DataFrame.

        Returns
        -------
        pandas.DataFrame
            Columns: area, trips (entries into the area), travel_distance (veh m), travel_time (veh s, with the exit queues), average_speed (m/s), free_flow_speed (m/s), average_vehicles (veh).
        """
        dt = s.W.DELTAT
        rows = []
        for area in s.W.AREAS:
            distance = float(np.dot(area.active_trips, area.speed)) * dt
            vehicles = s.area_vehicles(area)
            time = float(vehicles.sum()) * dt
            rows.append({
                "area": area.name,
                "trips": sum(l.cum_arrival[-1] for l in area.entry_links),
                "travel_distance": distance,
                "travel_time": time,
                "average_speed": distance / time if time > 0 else area.V(0.0),
                "free_flow_speed": area.V(0.0),
                "average_vehicles": float(vehicles.mean()),
            })
        return pd.DataFrame(rows, columns=["area", "trips", "travel_distance", "travel_time", "average_speed", "free_flow_speed", "average_vehicles"])

    def _with_tubs(s, draw, state, **kwargs):
        """Draw the network with a method of ``Analyzer``, and add each area as a tub.

        Parameters
        ----------
        draw : callable
            Returns the figure.
        state : callable
            Number of vehicles, color and text of an area.
        """
        nodes = s.W.NODES
        own = {l.end_node if l.is_entry else l.start_node for l in s._end_links()}
        s.W.NODES = [n for n in nodes if n not in own]  # the methods of Analyzer draw all nodes of the world
        try:
            fig = draw(**kwargs)
        finally:
            s.W.NODES = nodes
        ax = fig.axes[0]
        minx, maxx, miny, maxy = s._network_extents()
        for area in s.W.AREAS:
            vehicles, color, text = state(area)
            full = area.lane_length * area.V.kappa if hasattr(area.V, "kappa") else max(s.area_vehicles(area).max(), 1e-9)
            xy = np.array(list({(l.node.x, l.node.y) for l in area.links}))
            low, high = xy.min(axis=0), xy.max(axis=0)
            margin = max(0.1 * (high - low).max(), 0.03 * max(maxx - minx, maxy - miny))
            corner, (width, height) = low - margin, high - low + 2 * margin
            ax.add_patch(plt.Rectangle(corner, width, height * min(vehicles / full, 1.0), facecolor=color, edgecolor="none", alpha=0.6, zorder=3))
            ax.add_patch(plt.Rectangle(corner, width, height, facecolor="none", edgecolor="k", linewidth=1.5, zorder=4))
            ax.annotate(text, corner + (width / 2, height), fontsize=7, ha="center", va="bottom", zorder=12, bbox={"facecolor": "w", "edgecolor": "none", "alpha": 0.8, "pad": 1})
        ax.autoscale_view()
        fig.tight_layout()  # the tubs change the range of the axes
        return fig

    def network(s, t=None, **kwargs):
        """As ``Analyzer.network``, with the areas as tubs.

        A tub shows the vehicles at the time t, and its color is v / u of the area.
        """
        t = s.W.TMAX / 2 if t is None else t
        T = min(int(t / s.W.DELTAT), s.W.TSIZE - 1)
        cmap = plt.colormaps["viridis"]

        def state(area):
            vehicles, v = s.area_vehicles(area)[T], area.speed[T]
            return vehicles, cmap(v / area.V(0.0)), f"{area.name}\n{vehicles:.0f} veh, {v:.1f} m/s"

        return s._with_tubs(super().network, state, t=t, **kwargs)

    def network_average(s, **kwargs):
        """As ``Analyzer.network_average``, with the areas as tubs.

        A tub shows the average number of vehicles over the simulation.
        Its color is the delay ratio of the area: its travel time, with the exit queues, over the free-flow travel time of its travel distance.
        """
        df = s.area_to_pandas().set_index("area")
        cmap = plt.colormaps[kwargs.get("cmap", "jet")]

        def state(area):
            row = df.loc[area.name]
            pace_ratio = row["free_flow_speed"] / max(row["average_speed"], 1e-9)
            return row["average_vehicles"], cmap(np.clip(pace_ratio - 1, 0.1, 0.9)), f"{area.name}\n{row['average_vehicles']:.0f} veh, {row['average_speed']:.1f} m/s"

        return s._with_tubs(super().network_average, state, **kwargs)

    def network_anim(s, timestep_skip=10, duration=100, dpi=80, file_name=None, **kwargs):
        """As ``Analyzer.network_anim``, with the areas as tubs: the frames are those of ``network`` without the colorbar.

        Parameters
        ----------
        timestep_skip, duration, dpi, file_name
            See ``Analyzer.network_anim``.
        kwargs
            Options of ``network``.

        Returns
        -------
        str
            Path to the saved GIF file.
        """
        W = s.W
        if file_name is None:
            file_name = f"out_{W.NAME or 'unsim'}.gif"
        frames = []
        for t in range(0, int(W.TMAX), int(W.DELTAT * timestep_skip)):
            fig = s.network(t=t, legend=False, **kwargs)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi)
            plt.close(fig)
            buf.seek(0)
            frames.append(Image.open(buf).copy())
            buf.close()
        if frames:
            frames[0].save(file_name, save_all=True, append_images=frames[1:], optimize=False, duration=duration, loop=0)
        return file_name

    def mfd(s, figsize=(5, 4)):
        """Draw the flow-density relation of each area and the states of the simulation.

        The density of a state is the occupancy per lane length, which determines the speed.
        Its flow is that of the active trips, lambda v / L, so that a state is below the curve when exit queues occupy the area.

        Returns
        -------
        matplotlib.figure.Figure
            One axes per area, followed by the axes of the colorbars.
        """
        areas = s.W.AREAS
        fig, axes = plt.subplots(1, len(areas), figsize=(figsize[0] * len(areas), figsize[1]), squeeze=False)
        for ax, area in zip(axes[0], areas):
            n, active, v = (np.array(x) for x in (area.occupancy, area.active_trips, area.speed))
            L = area.lane_length
            rho = np.linspace(0, getattr(area.V, "kappa", 1.5 * n.max() / L), 500)[1:]
            ax.plot(rho, [r * area.V(r) for r in rho], "k-", linewidth=1, label="$\\rho V(\\rho)$")
            points = ax.scatter(n / L, active * v / L, c=np.arange(len(n)) * s.W.DELTAT / 60, s=8, cmap="viridis", zorder=3, label="simulated")
            fig.colorbar(points, ax=ax, label="t (min)")
            ax.set(xlabel="Density (veh/m per lane)", ylabel="Flow (veh/s per lane)", title=area.name)
            ax.legend()
        fig.tight_layout()
        return fig
