## 2.430 Lotsize Method

The option value specifies the lot-sizing heuristic to apply to the linear programming (LP) optimal solution to find a lot-sized solution. You can select one of the following values for the option:

- l Round : The special set of network problems that require all operation plans to be integers (min=0, mult=1, max=INFINITE) can be solved using the Round option value. This may not work if the consume\_per and produce\_per of all operations is not 1. If lpopt\_reopt is 0 (in the Generate Master Plan (LPOpt) process page, under the Basic tab, if the Disable Lotsize Reoptimization check box is selected), LPOPt rounds all non-integer operation plans up or down to the nearest integer. If lopot\_reopt is 1 , LPOpt performs the following tasks:
- o Binds the non-integer operation plans, deletes all side constraints, and solves all remaining objectives.
- o If still there are non-integer operation plans, LPOpt rounds the operation plans up or down to the nearest integer. This can create Negative on-hands (NOHs).

LPOpt reports of possible causes that include non-integer yields, more than one producing or consuming flow (presence of hyperarcs), non-integer WIP on buffers and so on.

- l Sweep : Operations are sequentially lot-sized with the objective of trying to stay close to the LP solution with respect to operation profiles.

Default: No value is specified. Lot-sizing is not performed.

