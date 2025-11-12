## 0.1511 Forecast netting for Configure To Order planning

In Configure To Order (CTO) mode, when a customer order is placed on a configuration, the forecast is placed for the subordinate items and not on FG. Thus, the forecast of subordinate is not netted as there is no demand.

The CTO enhancement for forecast netting addresses this issue by creating dummy customer orders for subordinate items in the preprocess of Generate Forecast Order and deletes them postprocess.

In case of direct distribution, the application calculates the dummy CustOrder:ShipDate as the difference between the ProductionMethod:LeadTime or ProductionStep:ProdDur and the CTOCustOrder:ShipDate.

In case of indirect distribution, the application considers both Network:TrasLeadTime and either of the ProductionMethod:LeadTime or ProductionStep:ProdDur. The difference between the LeadTimes and the CTOCustOrder:ShipDate is the dummy CustOrder:ShipDate. Dummy CustOrder:Qty is calculated based on the CTOCustOrder:Qty, BOM:DrawQty, and BOM:YieldFactor values.

For example, the CTOCustOrder:Qty=100, BOM:DrawQty=2, BOM:YieldFactor= 80.000, then the dummy CustOrder:Qty=250 [( 100 * 2)/0.8 ].

The application populates the CTOSubordLog table with the details of all dummy customer orders of subordinate items. These dummy customer orders are deleted from both the CustOrder and CTOSubordLog tables after the Generate Forecast Order is run.

