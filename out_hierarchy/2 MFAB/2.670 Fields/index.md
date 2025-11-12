## 2.670 Fields

- l Duration: Specifies the period during which Dynamic Deployment resolves deployment exceptions. The duration you specify, added to OHPost, defines the Dynamic Deployment horizon.

You can define either a Dynamic Deployment duration or a stock available duration, or both. For example: to specify different Dynamic Deployment durations for different item families, you can leave the Duration option blank. When Dynamic Deployment processes an item family, it uses the Stock Available Duration (SKUDeploymentParam:StockAvailDur) for each SKU in that item family instead. The Stock Available Duration is used as a Dynamic Deployment duration if:

- o Item:DDSKUSw is set to Y.
- o SKUDeploymentParam:DynDeplDur is set to 0.
- o The Duration option in the Calculate Network Rebalancing Recommended Shipment process is blank.

Either the Duration or the stock available duration can be set to zero. If both are set to zero, Dynamic Deployment does not process the SKU and generates an exception message in the SKUException table.

For destination SKUs, you can also specify a Dynamic Deployment Duration that overrides the duration on the Calculate Plan process page. To specify, set Item:DDSKUSw to Yes, then specify a duration by SKU in SKUDeploymentParam:DynDeplDur. See the Item and SKU tables.

- l Consume Option: Use to determine how Dynamic Deployment handles future shortages, surplus, supply and demand.
- o None: Dynamic Deployment makes the best overall decisions that satisfy shortages.
- o Consume Supply: Dynamic Deployment retains supply at a source location to fill later shortages at that source location instead of resolving nearer term shortages at an alternate location.
- o Consume Demand: Dynamic Deployment satisfies the demand with later supply at that location instead of using an alternate shipment from an alternate location within the Dynamic Deployment duration.
- l Respect Fairshare: Determines whether Dynamic Deployment considers fair-share recommended shipments as a source of supply and demand within the Dynamic Deployment horizon.
- o Cleared : Dynamic Deployment deletes Type 2 (Deployment Fairshare) recommended shipments and calculates shortage and surplus based on the remaining recommended shipments. If the overall surplus is less than the overall shortage, Dynamic Deployment does not delete Type 2 recommended shipments and does include them in shortage and surplus calculations.
- o Checked : Dynamic Deployment keeps Type 2 (Deployment Fairshare) recommended shipments and does include them in its shortage and surplus calculations.
- l Alternate Sourcing Penalty: Determines whether Dynamic Deployment applies the alternate source penalty costs (specified in DynDepSrc:AltSrcPenalty) in addition to the transportation and restocking costs in calculating the costs of supplying the inventory from an alternate location.
- o Checked : Applies the alternate source penalty costs.
- o Cleared : Does not apply the alternate source penalty costs.

