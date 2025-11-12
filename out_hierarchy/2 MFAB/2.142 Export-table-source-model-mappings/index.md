## 2.142 Export table-source model mappings

Each export table can support one or more source model. The following are the supported export tablesource model mappings:

|                        | SOURCE MODEL   | SOURCE MODEL   | SOURCE MODEL   | SOURCE MODEL   | SOURCE MODEL   |
|------------------------|----------------|----------------|----------------|----------------|----------------|
| EXPORT TABLE           | SUPPLYMETHOD   | SKU/RES        | SKU/RES PLAN   | DEMAND         | SCHEDSUPPLIES  |
| CustOrderStatus        |                |                |                | Y              |                |
| FcstOrderStatus        |                |                |                | Y              |                |
| SKUException           | Y              | Y              |                | Y              |                |
| ResException           | Y              | Y              |                | Y              |                |
| ExceptionOrderRelation | Y              | Y              |                | Y              |                |
| PlanArriv              | Y              | Y              | X              |                | X              |
| PlanPurch              | X              | Y              | X              |                | X              |

|                    | SOURCE MODEL   | SOURCE MODEL   | SOURCE MODEL   | SOURCE MODEL   | SOURCE MODEL   |
|--------------------|----------------|----------------|----------------|----------------|----------------|
| EXPORT TABLE       | SUPPLYMETHOD   | SKU/RES        | SKU/RES PLAN   | DEMAND         | SCHEDSUPPLIES  |
| PlanOrder          | Y              | Y              | X              |                | X              |
| ProductionTarget   | Y              | Y              | X              |                | X              |
| SourcingTarget     | Y              | Y              | X              |                | X              |
| DepDmdStatic       | Y              | Y              | X              |                | X              |
| ResLoadDetail      |                | Y              | X              |                |                |
| PlanProxyInventory | Y              | Y              | X              |                | X              |
| StockOrderStatus   |                |                |                | Y              |                |
| Inventory          |                | Y              |                |                |                |
| IndDmdLink         | Y              | Y              | X              | Y              | X              |
| ResLoadIndDmdLink  | Y              | Y              | X              | Y              | X              |

