## 2.594 Run the Calculate Requirement Plan process

The Calculate Requirement Plan process provides the net requirement for a SKU and its Bill of Material (BOM) items placed upstream in the supply chain. It generates an unconstrained plan output by respecting the SKU's modeling constraints and not the capacity constraints. This means that the resources shared across multiple SKUs can be overloaded.

The process generates requirements by going through the demands, level by level, considering that resources can be overloaded in the supply plan. Supply plans may consist of purchases for the raw materials, production plans for the intermediate stages, distribution plans for the finished goods from the plants to the distribution centers, warehouses and customer facing locations. These supply plans are generated based on demand plans, which may consist of forecast orders, customer orders and safety stock orders.

