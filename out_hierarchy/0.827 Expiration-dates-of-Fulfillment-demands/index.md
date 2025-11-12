## 0.827 Expiration dates of Fulfillment demands

The highest-level source SKU of the distribution network processed by Fulfillment serves as the lowest level independent demand SKU for Enterprise Supply Planning.

<!-- image -->

The steps to be followed when using Enterprise Supply Planning DSI with Fulfillment demands are:

1. Run Fulfillment Calculate Plan to convert independent demands or distribution demands (SKU:ReplenType =1) at both the warehouse and distribution center to a plan shipment at the plant (SKU:ReplenType =4).

Plan arrivals are generated to replenish plan shipment demands considering the expiration dates. These expiration dates are required for plan arrival expiration date.

2. Run Enterprise Supply Planning Generate Forecast Orders to convert the plan shipment demands to forecast orders.

Note: The expiration of the forecast orders (FcstOrder:ExpDate) are the same as the plan arrivals (PlanArriv:ExpDate).

The intransit-Out demands are also converted to forecast orders, where (FcstOrder:ExpDate) is same as the vehicle load line expiration date (VehicleLoadLine:ExpDate).

Note: When the vehicle load line and plan arrival or firm plan arrival expiration dates are earlier than respective scheduled arrival dates, it is invalid and an exception is generated.

