## 2.634 Enterprise Supply Planning process output

- l Plan orders, plan arrivals, and plan purchases. Depending on the type of supply method used to create supply, the PlanOrder, PlanArriv, and PlanPurch tables are updated.
- l Dependent demands. They are created when processing scheduled receipts and plan orders. Dependent demand related information is updated in the DepDmdStatic table.

Note : Dependent demands can also be imported from an external source into the ImpDepDmdStatic table. For the MAP and LPOpt solvers, the ImpDepDmdStatic table is used to define the requirements of the alternate BOM components for the scheduled receipts.

- l Bucket-wise loads on resources, caused by supply orders (PlanOrder, PlanArrival, SchedRcpt, or VehicleLoadLine) are updated in the ResLoadDetail table.
- l Exceptions when working with a resource are updated in the ResException table.
- l Exceptions when working with a SKU are updated in the SKUException table.
- l The relationship between the independent demands, scheduled supplies, and exceptions generated are updated in the ExceptionOrderRelation table.
- l Information on how supply met a customer order is updated in the CustOrderStatus table.
- l Information on how supply met a forecast order is updated in the FcstOrderStatus table.
- l Information on how supply met a stock order is updated in the StockOrderStatus table.
- l Information of supply linked to demand orders, for each SKU that is part of the data selection, is updated in the OrderLink and IndDmdLink tables, if the Generate Supply and Demand Links option is selected in the Generate Master Plan (MAP) or Generate Master Plan (LpOpt) process page and if SKUPlanningParam:PegSw is 1.

