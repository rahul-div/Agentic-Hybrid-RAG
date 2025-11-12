## 0.1106 Workflow 2 : LPOPT Map Clean Up is selected in LPOPT Solver Workflow

1. MAP solver plans match coded demands using match coded supply.
2. Non-match coded customer orders are planned by MAP using non-match coded supply. Nonmatch coded forecast orders are not planned by MAP and sent to the LPOpt solver for planning.
3. If CustOrder:OnlyProjectSw is 0 and the quantity is more than CustOrder:ProjectShortQty, after planning by the MAP solver, the remaining demands are sent to the LPOpt solver for planning.
4. Match coded supply quantities that remain after MAP planning are not sent to the LPOpt solver.
5. Non-match coded supply quantities that remain after MAP planning are sent to the LPOpt solver.

Note : After MAP planning, the netted capacity is available for LPOpt planning.

