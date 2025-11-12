## 2.638 CTO workflow

This process creates corresponding input data in the following input tables:

- l Item
- l SKU
- l SKUDemandParam
- l SKUPlanningParam
- l SKUSafetyStockParam
- l ProductionMethod
- l ProductionStep
- l Sourcing
- l PurchMethod
- l BOM
- l AltBOM
- l CustOrder

For each CTO record in the following transaction tables, the item is updated with CTO item:

- l PlanOrder
- l PlanArriv
- l PlanPurch
- l SchedRcpts
- l VehicleLoadLine
- l Inventory
- l PurchOrder

Run the LevelSku process and the Generate a Master Plan (MAP) process with the Calculate Batch Numbers check box selected.

Note: This feature is supported by all solvers in both Live and Scenario modes.

