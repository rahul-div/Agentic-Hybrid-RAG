## 0.1046 Notes :

- l You can constraint supply for the most upstream SKUs using this method.
- l For a SKU, if a supplier constraint is specified in the supply method and at the SKU level, the constraints specified in the supply method are considered when the Generate Master Plan process is run.
1. In the Cal table, enter appropriate values to define a Supply Inventory calendar (Cal:Type is 18 ).
2. In the CalPattern table, enter appropriate values to define a pattern for the Supply Inventory calendar.
3. In the CalAttribute:Attribute column, enter 27 - Qty and in the corresponding CalAttribute:Value column, enter the supply quantity for a SKU. The SKU is constrained by this quantity.
4. In the SKUPlanningParam:SuppInvCal column, enter the Supply Inventory calendar name, to associate the calendar with the SKU.

