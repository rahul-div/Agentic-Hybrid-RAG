## 0.843 Validate scheduled and firm supply

If the scheduled or firm supply (Inventory, SchedRcpts, PurchOrder, VehicleLoadLine, Firm PlanOrder, Firm PlanArriv, firm PlanPurch) expiration date is earlier than its available date, then this supply is treated as an invalid supply. In this case, an exception is generated and this supply is not considered for planning.

If the item is perishable but its scheduled or firm supply (Inventory, SchedRcpts, PurchOrder, VehicleLoadLine, Firm PlanOrder, Firm PlanArriv, firm PlanPurch) has an expiration date of 01/01/1970, the supply is treated as an invalid supply. An exception is generated and this supply is not considered for planning.

