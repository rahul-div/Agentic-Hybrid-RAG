## 2.668 Calculate Network Rebalancing Recommended Shipment process

Run the Calculate Network Rebalancing Recommended Shipment process for generating recommended shipments that are used to resolve shortages before Generate Master Plan / Calculate Master Plan is run.

The Calculate Network Rebalancing Recommended Shipment process (hereafter called Dynamic Deployment) always resolves shortages at destination SKUs by generating recommended shipments from possible sources for the lowest cost. The optimization algorithm used by Dynamic Deployment is instructed to ship on existing lanes when feasible, or to find alternate sources with the lowest cost, based on multiple costs and constraints, that are as close as possible to the location being replenished.

Dynamic Deployment runs for those items in the Search criteria with an Item:DynDepOption setting of 2 or 3. You can run this process independent of other Plan processes, in Live or Scenario mode.

