## 0.1196 Safety Stock consumption during the incremental planning using the Deep Tree solver

When planner adds a demand, the Deep Tree incremental solver releases the inventory by dropping the safety stock to satisfy this demand. With this, the safety stock level may go down to enable the demand satisfaction. If the safety stock is consumed by any other demand at any point in the base plan, then that safety stock is not eligible to be consumed by demands added in the incremental plan.

Note : The releasing of safety stock inventory is part of the Deep Tree incremental solver only, it is not applicable for the base plan.

Deep Tree incremental solver plans the new demand in the following way:

1. Consume the alternate item inventory at the same location if an effective supersession relationship is defined.
2. Consume the main item inventory at the same location.
3. Consume the safety stock for main item at the same location.
4. Consume the safety stock for an alternate item at the same location if an effective supersession relationship is defined.
5. Consume the main item inventory at different locations, if DynDepSrc (inventory rebalancing) is defined.
6. Consume the main item safety stock at different locations, if DynDepSrc (inventory rebalancing) is defined.
7. Create a new supply.

