## 0.1288 Following is the data setup:

- l MasterPlanning.DeepTree. OverloadResWhileConsumingExcess = FALSE
- l Excess consumption duration for Bulk = 7 Days
- l Bulk resource Daily capacity = 100 with production rate as 1 and MinQty = 1000
- l FG1 and FG2 resources have hard constraint with daily capacity = 100
- l Capacity for FG1 and FG2 resources are not available from 9th July to 15th July
- l ProductionMethod:Splitordersw = 1 and Production method:MinQty = 300 for FG1 and FG2
- l Min Qty for BOM is defined as 1000 from production method.
- l The SKU:StorableSw is set to 0 only for the non-storable subordinate.

From the SKUMatAllocParam:ExcessConsumDur and SKUMatAllocParam:ExcessLookAheadDur columns, you can determine the time duration within which the bulk should be consumed and the duration within which requirements should be pulled ahead and prebuilt.

The Calculate Requirement process which is mandatory as pre-process for the excess consumption process, populates the ProdRequirement table.

When the Calculate Master Plan process is run, during independent demand planning, the demand of FG1 with ShipDate as 7 July 2021 is processed since SplitOrderSw for production method of FG1 is defined as 1. It splits the plan orders for each bucket and creates 3 plan orders of 100 with start date as 6 July 2021, 7 July 2021 and 8 July 2021 with SchedDate as 7 July 2021, 8 July 2021 and 9 July 2021 respectively. Bulk production is scheduled on 6 July 2021 for 1000 qty. The ExcessConsumDur for the

BOM is 7 days and the bulk become unusable after 13 July 2021. If there is no resource capacity available for FG1 from 9 July 2021, there will be no plan orders created for FG1 for the bulk. Application validates for resource capacity on FG2 and pack out the excess bulk by creating plan orders with SchedDate of 7 July 2021, 8 July 2021, and 9 July 2021 respectively. Remaining bulk of 400 qty is wasted due to unavailability of the resource to produce parent and is displayed as NonStorableWastageqty as a part of the plan order.

Similarly, independent demand for FG2 on 20 July 2021 is processed and bulk is created on 16 July 2021. ExcessConsumDur for the BOM is 7 days, the bulk become unusable after 23 July 2021 so the remaining bulk of 100 is wasted and is displayed as NonStorableWastageqty as a part of the plan order.

