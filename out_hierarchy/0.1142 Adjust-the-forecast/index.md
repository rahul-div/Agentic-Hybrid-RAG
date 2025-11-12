## 0.1142 Adjust the forecast

Enterprise Supply Planningprovides several rules that determine how customer orders can be used to adjust the forecast. The forecast is adjusted only within the customer order duration (SKUDemandParam:CustOrderDur) which is calculated as the period starting at SKU:OHPost (or Loc:OHPost if the SKU:OHPost is blank) and ending at OHPost + SKUDemandParam:CustOrderDur. If the SKUDemandParam:CustOrderDur = 0, the customer orders before SKU:OHPost are available at SKU:OHPost for adjustment and subsequently for consumption. See Consume the forecast.

Note : Enterprise Supply Planningdoes not ignore any customer order within or outside of CustOrderDur. If there are forecasted customer orders beyond CustOrderDur, you can use a forecast consumption rule for the corresponding SKUs.

Customer orders that meet the following criteria are used to adjust the forecast:

- l The CustOrder:FcstSw is set to Yes. This tells the system that the order is a part of the forecast.
- l The customer order ship date (CustOrder:ShipDate) is earlier than or equal to the customer order duration (SKUDemandParam:CustOrderDur) from the SKU:OHPost.
- l The customer order ship date is earlier than or equal to the SKU:OHPost.

The forecast adjustment rules (SKUDemandParam:FcstAdjRule) are applied to the allocated total forecast (SKUProjStatic:AllocTotFcst) and the forecasted customer orders.

You can review the adjusted forecast for a SKU by viewing the total adjusted allocated forecast (AdjAllocTotFcst) and the total forecasted customer orders (AdjFcstCustOrders) columns in a SKUProjStatic Flexible Editor page after running the Store SKU Projection process or by using the Plan Analysis tool.

