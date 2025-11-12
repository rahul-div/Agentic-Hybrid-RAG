## 2.241 AGGREGATECOVDURSUPPLIES

The MasterPlanning.AggregateCovDurSupplies property is used to aggregate the SKU supplies with MPS rule = 1 (MPS Coverage duration). When you set this property to TRUE , DeepTree (DT) aggregates all the newly created supplies (Plan order, Plan purchase, and Plan arrival) of the same supply method within the same coverage duration.

If the MasterPlanning.DeepTree.AggregateCovDurSuppliesAfterEachDemand property is set to TRUE , the supplies created are aggregated based on the CovDurSchedDate after every independent demand planning.

Default value

True

Used by

Calculate Master Plan process

