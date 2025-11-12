## 2.651 Run Allocate Materials process

Run the Allocate Materials process to allocate the supply of the aggregate SKU (subordinate SKU) to the finished goods SKU (parent SKUs) depending on the rules specified.

The Allocate Materials process adjusts or creates plan orders for the finished good SKUs based on the supply available at the aggregate SKU. It also adjusts or creates dependent demands at the aggregate level to accommodate the plan orders of finished good SKUs. If under supply or excess supply occurs, the Allocate Material process allocates under supply and excess supply proportionally.

Before you run the Allocate Materials process, you must setup the SKUMatAllocParam table for both the aggregate and finished good SKU. The following values are recommended:

- l AllocRule: 3 - Fair share. The aggregate SKUs supply quantity is fair-shared among the finished good SKUs.
- l ExcessAllocFactor: 1 - Allocation factor ratio. The aggregate SKUs supply quantity is equally distributed among the finished good SKUs.
- l ExcessAllocRule: 5 - Use current demand, then total demand.
- l ExcessProdRule: 2 - Always increase production.
- l InfeasibleOpt: 1 - Exceptions only.
- l LotSizeOpt: 2 - Never round. No rounding at the finished good SKU level.
- l MatAllocType: 1 - Parent SKU - set this for the finished good SKUs.
- l ParentPriority: 1 - Equal priority to all finished good SKU.
- l ProdConsumptionDur: The maximum early duration of the aggregated demand.
- l ProdDelayDur: The maximum late duration of the aggregated demand.
- l ProdExpediteDur: Determines how much earlier the parent plan order quantities can be moved to consume the subordinate's bulk supply.
- l SupplyAccumOpt: 2 - Accumulate unused supply.

