## 2.373 Examples

FG1 and FG2 belong to StorageGroup FG with StorageClass as 1 (Volume). FG1:Vol is 1.5 and FG2:Vol is 2. Inventory is available for FG1@PL SKU on 3/20/2016 (750 units) and for FG2@PL SKU on 3/20/2016 (1000 units). BufferLeadTime is 3 days for FG1@PL and FG2@PL SKU. CustOrder is Placed at FG1@PL SKU for 750 units due on 3/20/2016 and at FG2@PL SKU for 1000 units due on 3/20/2016. Plan start date is 3/15/2016, Storage Capacity is 4000 throughout the Plan Horizon. Considering BufferLeadTime, we should see Storage consumption of 3125 from 3/17/2016 to 3/20/2016 by the following calculation: 1.5 *750 + 2*1000 = 3125

For LPOpt to respect the supply hold period when planning for fresh production or shipment, the minimum cover constraint must be respected before meeting the demand.

Hence the min\_cover\_violation oblevel needs to be placed above the amt\_not\_satisfied oblevel,. This objective minimizes the total amount by which carried-over inventory dips below the minimum days of cover safety stock level (minimum time based safety stock level).

FG1 and FG2 belong to StorageGroup FG with StorageClass as 1 (Volume). FG1:Vol is 1.5 and FG2:Vol is 2.. There is no inventory for FG1 and FG2. For the RM@PL SKU, InfinteSupplySw is 1. RM is manufactured into FG1 and FG2.

For fresh supply to consume storage during the Supply Hold Period we need to model SupplyHold (number of days) in SKUEffInventoryParam. For FG1@PL SKU SSCovDur is three days and for FG2@PL SKU SSCovDur is three days. In SKUSafetyStockParam, SSRule is 11 for FG1@PL and FG2@PL SKUs. When defining the objective levels, min\_cover\_violation is a high priority oblevel (above the amt\_not\_satisfied oblevel). Plan start date is 3/15/2016 and storage capacity is 4000 throughout Plan Horizon. There is no manufacturing capacity constraint and the manufacturing lead time is zero days. CustOrder is placed at FG1@PL SKU for 750 units due on 3/20/2016 and at FG2@PL SKU for 1000 units due on 3/20/2016. In this case, FG1 and FG2 should be made on 3/17/2016 and storage should be consumed from 3/17/2016 to 3/20/2016. The storage consumption is given by the following calculation: 1.5 *750 + 2*1000 = 3125.

