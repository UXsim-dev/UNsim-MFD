# Sioux Falls Network Data

This directory contains the Sioux Falls network files (`siouxfalls_*.csv`) sourced from [UXsim](https://github.com/toruseo/UXsim) (MIT License), originally derived from the [Transportation Networks for Research](https://github.com/bstabler/TransportationNetworks) repository.
The original dataset is provided for academic research purposes only, and publications using it should cite the original source.

| File | Description | Columns |
|---|---|---|
| `siouxfalls_nodes.csv` | 24 nodes | `name`, `x`, `y` |
| `siouxfalls_links.csv` | 76 directed links | `name`, `start`, `end`, `length`, `u`, `kappa`, `merge_priority` |
| `siouxfalls_demand.csv` | Constant demand rates over 0--4800 s | `orig`, `dest`, `start_t`, `end_t`, `q` |
| `siouxfalls_demand_short.csv` | Same total trips generated over 0--2400 s | `orig`, `dest`, `start_t`, `end_t`, `q` |

## Notes

- Node coordinates are formatted like longitude and latitude, but are synthetic values constructed to reproduce the schematic layout of LeBlanc et al. (1975).
- Link `length` equals 1000 times the free-flow travel time in the original dataset and does not match the Euclidean distance between node coordinates (the ratio ranges from 0.5 to 8.1).
- Each of the 528 origin-destination pairs appears as two identical rows in the demand files, totaling 37,501 trips.
