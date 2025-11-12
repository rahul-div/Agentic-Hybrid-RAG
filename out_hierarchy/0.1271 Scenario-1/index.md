## 0.1271 Scenario 1

Excess consumption plan orders cannot be created after independent demand planning due to resource capacity constraint and the remaining bulk is shown as wastage quantity into plan order.

MasterPlanning.DeepTree.OverloadResWhileConsumingExcess = FALSE

Daily capacity for Bulk = 100 with a production rate as 1000 and MinQty = 50000

FG has hard constraint with daily capacity = 100 and production rate = 10

<!-- image -->

From the ProductionMethod table, it is seen that the Min Qty for item BOM is 50000. The SKU: StorableSw defines, if an item is an excess consumption item. The SKU: StorableSw is set to 0 only for the non-storable subordinate.

From the SKUMatAllocParam: ExcessConsumDur and SKUMatAllocParam: ExcessLookAheadDur columns, you can determine how much time the bulk is to be consumed and the duration within which requirements are to be pulled ahead and prebuilt.

The Calculate Requirement process, which is a mandatory pre-process for the excess consumption process, populates the ProdRequirement table. Consider that when the Calculate Master Plan process is run, during independent demand planning, the demand with ShipDate as 7/13/2015 is processed. Bulk production is scheduled on 7/8/2015. The ExcessConsumDur for the BOM is 4 days, hence, the bulk becomes unusable after 7/12/2015 leading to the remaining bulk being wasted and which shows in the NonStorableWastageqty column as a part of plan order.

