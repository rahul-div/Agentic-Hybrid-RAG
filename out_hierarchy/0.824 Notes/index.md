## 0.824 Notes :

- l For perishable items, the on hand value specified for the SKU is not considered and an exception is generated. You must specify the on hand quantity in the Inventory table with an expiration date (Inventory:ExpDate).
- l DSI logic is supported in SKU-based replenishment only. For perishable items, the system plans for SKU-based replenishment irrespective of whether you select SKU-based replenishment.
- l Only MPS rule 3 (SKUPlanningParam:MPSRule) is supported for perishable items. If you specify MPS rule 1 for perishable SKUs, the system still plans all SKUs based on MPS rule 3.

