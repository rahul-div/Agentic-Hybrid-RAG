## 0.1480 Workflow

The workflow of the quarantine process is as follows:

1. Define SKUPlanningParam:SaleDelayDur for all finished goods at SKU level.
2. Define SKUPlanningParam:EarliestSellDate at the following lot levels:
3. l Inventory lots
4. l Finished good production WIP lot
5. l Finished good in-transit lot
6. l Finished good purchase order
3. Solver computes SKUPlanningParam:EarliestSellDate at the following order levels:
8. l Production order
9. l Distribution order
10. l Purchase order
4. Solver schedules finished goods production to meet the independent demand offset by the SKUPlanningParam:SaleDelayDur from the independent demand need date.

Note : Solver can schedule internal shipments within the enterprise locations while the product is under quarantine. It cannot schedule the independent demands to be shipped out of the enterprise using the inventory that is still under quarantine.

PLANT

PLANT

d1-Jul ot-vull

bb-Jul d2-Jul

ds-Jul

04-Jul to-Jul

