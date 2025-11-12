## 2.1540 Step D: Sort recommended shipments

In this step, the algorithm sorts the recommended shipments according to your defined prioritization strategy(See Define prioritization strategies), as follows:

1. Sorts the retrieved recommended shipments first by RecShip:MustGoSw and then by DepartureDate.
2. Sorts by your selected prioritization strategy on the process page of the Build Transportation Loads process. Recommended shipments belonging to multiple lanes participating in the same multi-pickup lane group are prioritized together, consequently you must set up the prioritization strategy accordingly.

