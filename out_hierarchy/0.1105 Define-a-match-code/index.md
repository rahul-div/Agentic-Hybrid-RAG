## 0.1105 Define a match code

You can use the match code feature to reserve certain scheduled supplies (Work in Progress (WIP)) for consumption by specific demands.

To mark the WIP:

1. Enter a match code in the CustOder: Project or FcstOrder: Project column.
2. Enter the same match code in the Project column of the tables associated with the scheduled supplies (PurchOrder, SchedRcpts, and VehicleLoadLine), firm supplies (PlanArriv, PlanOrder, and PlanPurch), and inventory (Inventory).

Note : For the Generate Master Plan process to consider the match code defined, when generating a master plan, select the Match Project Code check box in the Generate Master Plan process page.

Deep Tree, SPARQ

Does not support the Match code feature.

MAP

Supports the Match code feature.

When the Generate Master Plan process is run, to allow the common pool supply to be consumed along with the reserved (project coded) supply, to meet the project coded demand, select the Allow Common Supply to Meet Project Coded Demand check box in the Generate Master Plan process page.

LPOpt

Typically, the match code function is supported only in the MAP solver. However, when the Generate Master Plan (LPOpt) process is run to generate a supply plan, with the Match Project Code check box selected, the LPOpt match code workflow is initiated. There are two possible workflows based on the LPOPT Solver Workflow value in the Generate Master Plan (LPOpt) process page.

Workflow 1 : LPOPT only is selected in LPOPT Solver Workflow

1. MAP solver plans match coded demands using match coded supply.
2. Non-match coded demands are not planned by MAP and sent to the LPOpt solver for planning.
3. If CustOrder:OnlyProjectSw is 0 and the quantity is more than CustOrder:ProjectShortQty, after planning by the MAP solver, the remaining demands are sent to the LPOpt solver for planning.
4. Match coded supply quantities that remain after MAP planning are sent to the LPOpt solver.
5. Non-match coded supply quantities are not planned by MAP and sent to the LPOpt solver.

