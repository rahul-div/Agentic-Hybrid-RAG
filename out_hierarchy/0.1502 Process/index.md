## 0.1502 Process

1. Define the CCP SKUs by setting SKUDemandParam.CCPSw=1 for the required component SKUs.
2. Plan the forecasts defined for the CCP SKUs. The supply for these forecasts is available for consumption by the downstream demands as delivery plan of these forecasts is deleted.
3. Plan the remaining customer orders and forecast orders at non-CCP SKUs.
4. Plan the forecasts at CCP SKUs again. In the second run for these forecasts, new supply is not created, rather the remaining supply created during the first run and after consumption by the downstream demands, is available. Update the CCP FcstOrder:ConsumedQty and the FcstOrder:Qty .
5. Plan the stock order for CCP SKUs.

