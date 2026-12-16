# Origin of the cavity simulator

`source/` and `configs/` are a snapshot of the Double-Lid-Cavity package by George Makrygiorgos
(https://github.com/gmakrys/Double-Lid-Cavity, commit `ab74826c168ad3a4d2538f0ceec80771e1abe787`) with the local changes that were in
place when the runs of the paper were made. `changes_from_upstream.diff` lists these changes
(`git diff` of `source/` and `configs/` against that commit); `configs/obstacle_demo.yaml` is new.
The two fixed obstacles and the sidewall penalty are added in `../obstacle_setup.py`.

The upstream package declares the MIT License in its `pyproject.toml` (copyright George Makrygiorgos);
the snapshot is distributed here under the same license.
