## 0.1505 MAP

Supports CCP workflow using SKUDemandParam:CCPSw .

SPARQ

Does not support this feature.

Deep Tree

Normally, all the demands (except stock order) placed on the CCPSW SKU (SKU having SKUDemandparam.CCPWSW=1) consumes the CCP SKU Forecast.

The CCPPropagateSw column in the SKUDemandParam table is used to control the consumption of the forecast at CCP SKU. The independent demands coming from the downstream SKUs which have CCPPropagateSw=1 consumes the CCP SKU Forecast. The independent demands coming from the SKUs which have CCPPropagateSw=0 does not consume the CCP SKU forecast if the forecast order is met and has a supply assigned to it.

