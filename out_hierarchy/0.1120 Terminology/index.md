## 0.1120 Terminology

- l Forecasted Customer Orders (SKUProjStatic:FcstCustOrders): Customer orders that are expected to be received. FcstCustOrders are indicated by setting the CustOrder:FcstSw column to 1.
- l Allocated Total Forecast (SKUProjStatic:AllocTotFcst): Forecast that is allocated based on the allocation calendar and prorated by time or demand to date.
- l Adjusted Forecasted Customer Orders (SKUProjStatic:AdjFcstCustOrders): Contribution of customer orders towards total independent demand.

- l Adjusted Allocated Total Forecast (SKUProjStatic:AdjAllocTotFcst): Contribution of the allocated total forecast towards total independent demand after adjustments for customer orders.
- l Non-forecasted Customer Orders (SKUProjStatic:NonFcstCustOrders): Unexpected customer orders.
- l Total Independent Demand (SKUProjStatic:TotDmd): AdjAllocTotFcst + AdjFcstCustOrders + NonFcstCustOrders.

