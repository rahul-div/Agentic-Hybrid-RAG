## 0.916 Where:

- l N = SKUSafetyStockParam:MSEPer
- l j = SKUSafetyStockParam:MSELag
- l i = ranges from 1 to N
- l SKUHist(i) = Demand quantity for the SKU which is i periods earlier than the demand post date (SKUSafetyStockParam:DmdPostDate) and where i ranges from a value of 1 to N. One of the following is implied:

N

[ (SKUHistFcstig) - SKUHist,jy2

i= 1

N

If there is an existing value in MSE:MSE, the system smooths it with the new SKU errors using the following equation

New MSE:MSE = ((1 - SKUSafetyStockParam:NetFcstMSESmConst) × existing MSE:MSE) + (SKUSafetyStockParam:NetFcstMSESmConst × (total errors2))

Where Total Error = Summation of (Square root (DFUtoSKU:AllocFactor * DFUtoSKU:ConvFactor2) * DFU.NetFcstError)

- l Calculate safety stock based on a demonstrated forecast error (CalcMSERule = 3). Using history data as well as historical forecast data retrieved from the SKUHist and SKUHistFcst tables, the Calculate Statistical Safety Stock process gives an approximation of error in the forecasted demand as compared to the actual demand data based on the lag specified in SKUSafetyStockParam:MSELag.

