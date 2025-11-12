## 0.1397 Define a selling price at order level

You can define a selling price for each SKU, at the customer order and forecast order level.

Use the CustOrder:UnitPrice field to define the unit selling price of a SKU, at the customer order level.

Use the SKUDemandParam:UnitPrice field to define the unit selling price of a SKU, at the forecast order level. This value is applicable for the entire planning duration.

To define the time varying selling price of a SKU, at the forecast order level, do the following:

1. Define a price calendar (Cal:Type is 22) in the Cal table.
2. Define a pattern for this calendar in the CalPattern table.
3. For this calendar, specify the CalAttribute:Attribute field value as Selling price. Specify the associated unit selling price in the CalAttribute:Value field.
4. Associate this calendar to a forecast order by specifying this calendar name in the SKUDemandParam:PriceCal field.

