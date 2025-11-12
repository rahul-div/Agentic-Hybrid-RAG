## 0.1526 Calculate surplus

Dynamic Deployment multiplies Safety Stock (SKU projection SS) by the value in SKUDeploymentParam:SurplusSSFactor to determine the minimum level of safety stock that must be maintained at a location. Surplus is the incremental quantity of product that is removed from a location without reducing the on hand below the minimum safety stock level at any time within the Dynamic Deployment horizon. For more information, see Run Dynamic Deployment.

Surplus is calculated as a daily instantaneous value at the first minute of the day.

To calculate surplus, Dynamic Deployment starts with SKUProjStatic:AltConstrProjOH - projection, and then subtracts out all supplies (SchedRcpts, CommitIntransIn, ActualIntransIn, and RecArriv) that become available later than the StockAvailDur. This calculation is executed from OHPost through the Dynamic Deployment duration.

