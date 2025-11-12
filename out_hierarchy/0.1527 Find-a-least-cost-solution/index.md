## 0.1527 Find a least cost solution

Dynamic Deployment moves product from sources with a surplus to destinations with shortages for the lowest cost. You can run Dynamic Deployment based only on transportation costs, or you can set values in the SKU table to have Dynamic Deployment consider the costs of stocking out or restocking a location.

To calculate the total cost of shipping one unit of product from one location to another, Dynamic Deployment uses the following equation:

(SurplusRestockCost) + (transportation cost × 1 + AltSrcPenalty) +

(IncStkoutCost * # of days late) - (InitStkoutCost + IncStkoutCost * duration of stockout) where:

- l Transportation cost : The cost of shipping one unit of product from one location to another using a specific transportation mode (TransMode:TransMode). Transportation cost is either calculated as:

Transportation cost (per unit) = Network:RatePerCWT × (Item:Wgt/100)

If Item:DDSrcCostSw = 1, then the transportation cost per unit is equal to the DynDepSrc:DynDepSrcCost.

- l Dynamic Deployment Initial Stockout Cost (SKUDeploymentParam:InitStkoutCost): The initial cost per unit of a stockout at a location. You can use this column to specify the locations with the highest priority when two or more locations have shortages at the same time and there is not enough surplus inventory available to resolve all of them. The higher the cost of a stockout at a particular location, the more likely that Dynamic Deployment uses the available surplus to resolve the shortage; assuming all other costs are equal, the lower the cost of a stockout, the less that the shortage at this location is resolved.

To tell Dynamic Deployment to consider only transportation costs and not stockout costs when finding a low cost solution, set SKU:InitStkoutCost and SKU:IncStkoutCost to 0.

- l Dynamic Deployment Ongoing Stockout Cost (SKUDeploymentParam:IncStkoutCost): The cost of product arriving late. Daily cost per unit of a stockout is calculated as SKU:InitStkoutCost plus the value in IncStkoutCost for each day that the location has a stockout, as illustrated below:

IncStkoutCost helps to balance stockout costs against transportation costs (based on Network:RatePerCwt). A higher value in this column increases the cost of product arriving late; a lower value decreases the cost. Dynamic Deployment weighs the cost of using a faster transportation mode to send product to the location on time against the cost of a prolonged stockout and select the lowest cost solution.

If you set InitStkoutCost and IncStkoutCost to 0, Dynamic Deployment considers only transportation costs and restocking costs, instead of stockout costs when finding a solution. So, even though selecting a more costly alternative transportation mode could avoid a prolonged stockout, Dynamic Deployment uses the slower, cheaper mode when transportation costs are the only consideration.

- l Dynamic Deployment Restocking Cost (SKUDeploymentParam: SurplusRestockCost ): The cost, per unit, of restocking a location when its surplus inventory is used to resolve a shortage. You can use this column to determine the source locations whose surplus is most likely to be used when Dynamic Deployment tries to resolve shortages. The lower the restocking cost, the more likely that Dynamic Deployment takes surplus inventory from that location; the higher the cost, the less likely that Dynamic Deployment uses that locations surplus inventory.

If you set this column to 0, Dynamic Deployment does not consider restocking costs when it finds the lowest cost solution.

- l Alternate Sourcing Penalty: The cost of an alternate source penalty (DynDepSrc:AltSrcPenalty).

This penalty consists of additional costs that you can assign for sourcing an item from a nonprimary sourcing location through Dynamic Deployment.

This setting is based on a per-unit cost and is added to the transportation costs for each shipment. This setting allows you to set additional costs, other than transportation and restocking costs, by item, by lane, and by mode.

This setting works in conjunction with the Alternate Sourcing Penalty checkbox on the Calculate Plan process page. If the checkbox is selected, Dynamic Deployment applies the AltSrcPenalty costs in addition to the transportation and restocking costs to determine the costs of supplying the inventory from an alternate location.

