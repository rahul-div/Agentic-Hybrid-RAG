## 2.420 Notes :

- l Single sweep approach : If Lotsize Direction is Up or Down , the lot-sizing approach is a single sweep approach. If Lotsize Check is Capacity (no material feasibility check is required), a single sweep up or down the supply chain is sufficient to lot-size operations. The LP solution itself defines the intended production profile for each operation and the basic stairstep logic is applied.
- l Multi sweep approach : If Lotsize Direction is Multiple , the lot-sizing approach is a multi-sweep approach. A multi-sweep approach is defined to overcome the problems with the single sweep approach. The approach makes three passes over the supply chain; a planning sweep up to determine intended profiles for the operations, a sweep down to apply the stairstep heuristic to each operation, and a final sweep up to remove possible Excess on-hands (EOHs).

