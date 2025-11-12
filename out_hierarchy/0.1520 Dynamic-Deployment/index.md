## 0.1520 Dynamic Deployment

Dynamic Deployment (i.e. Calculate Network Rebalancing Recommended Shipment process) is used for generating recommended shipments that are used to resolve shortages before Generate Master Plan / Calculate Master Plan is run.

Dynamic Deployment always resolves shortages at destination SKUs by generating recommended shipments from possible sources for the lowest cost. The optimization algorithm used by Dynamic Deployment is instructed to ship on existing lanes when feasible, or to find alternate sources with the lowest cost, based on multiple costs and constraints, that are as close as possible to the location being replenished.

In addition, Dynamic Deployment considers multiple transmodes within a given lane. It can evaluate the trade off of utilizing a more expensive, faster mode versus the cost of stocking out.

MAP, LPOpt, Deep Tree

Support this feature.

SPARQ

Does not support this feature.

