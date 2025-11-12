## 0.653 Co-product modeling and perishable items

When an item (primary or co-product) is defined as a perishable item, the respective plan order expiration date (PlanOrder:ExpDate) is calculated by considering the respective SKU's shelf life duration from the plan order's Scheduled date. PlanOrder:ExpDate = PlanOrder:SchedDate + SKUPerishableParam:ShelfLifeDur. Therefore, plan orders of primary and co-product SKUs can have different expiration dates depending upon the shelf life duration.

Note : Later demands on primary or co-product SKUs can consume the plan orders based on their expiration dates.

