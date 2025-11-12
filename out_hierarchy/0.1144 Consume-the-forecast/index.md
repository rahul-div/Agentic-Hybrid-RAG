## 0.1144 Consume the forecast

Forecast consumption is a process by which the allocated forecast is consumed by the forecasted customer orders outside the customer order duration (SKUDemandParam:CustOrderDur).

For each forecast that exists outside the customer order duration, the total adjusted allocated forecast (SKUProjStatic:AdjAllocTotFcst) is navigated along the primary consumption duration (SKUDemandParam:FcstPrimConsDur). The customer orders observed during the navigation are used to consume the forecast in the AdjAllocTotFcst. The consumed quantities are updated and stored in the FcstOrder:ConsumedQty column.

If the forecast is not fully consumed during the primary consumption duration, then the process is repeated (starting from the forecast date) for the secondary consumption duration in the opposite direction. The processing of a particular forecast is complete when:

- l The particular forecast is fully consumed.
- l The traversal is completed in both the primary and secondary directions.

The forecast consumption process then moves to the next forecast for consumption. The customer orders that are partially considered during the consumption of a forecast are still open for consideration during the primary or secondary traversals (as applicable) of the next forecast. See Terminology.

To control the consumption of the forecast outside the customer order duration, for all SKUs, set the following parameters:

- l Primary Forecast Consumption Duration : Defines the period of time in which the forecast is consumed during the primary consumption process: FcstPrimConsDur.
- l Secondary Forecast Consumption Duration : Defines the period of time in which the forecast is consumed during the secondary consumption process: FcstSecconsDur.

You can set these parameters by editing the SKUDemandParam table using the Flexible Editor (see Work with Flexible Editor pages).

Moreover, Enterprise Supply Planning provides several rules to determine how forecasts are consumed by the forecasted customer orders. Update the SKUDemandParam:FcstConsumptionRule column with one of the following rules:

- l If SKUDemandParam:FcstConsumptionRule = 0 : The forecasted customer orders do not consume any forecasts.
- l If SKUDemandParam:FcstConsumptionRule =1 : The system uses the SKU level primary forecast consumption duration specified in the SKUDemandParam:FcstPrimConsDur as the forward consumption duration and SKUDemandParam:FcstSecConsDur as the backward consumption duration. It iterates over the forecast orders change quantity one by one, finding customer orders to consume the forecast.
- l If SKUDemandParam:FcstConsumptionRule =2 : The system uses the SKU level primary forecast consumption duration specified in the SKUDemandParam:FcstPrimConsDur as the backward consumption duration and SKUDemandParam:FcstSecConsDur as the forward consumption duration. It iterates over the forecast orders change quantity one by one, finding forecast orders to consume the forecast.

- l If SKUDemandParam:FcstConsumptionRule =3 : The system uses the SKU level primary forecast consumption duration specified in the SKUDemandParam:FcstPrimConsDur as the forward consumption duration and SKUDemandParam:FcstSecConsDur as the backward consumption duration. It iterates over the customer orders change quantity one by one, finding forecast orders to consume.
- l If SKUDemandParam:FcstConsumptionRule = 4 : The system uses the SKU level primary forecast consumption duration specified in the SKUDemandParam:FcstPrimConsDur as the backward consumption duration and SKUDemandParam:FcstSecConsDur as the forward consumption duration. It iterates over the customer orders change quantity one by one, finding forecast orders to consume.

