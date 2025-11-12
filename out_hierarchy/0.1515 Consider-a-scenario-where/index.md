## 0.1515 Consider a scenario where:

- l For RM1@PL1, SKU:InfiniteSupplySw=1 and SKU is being manufactured into INT1@PL1, INT2@PL1, and INT3@PL1.
- l ProductionMethod and ProductionStep is modelled to manufacture the intermediate items INT1, INT2, and INT3.
- l ProductionStep:ProdDur=1 day for all the intermediate items.
- l There is enough production capacity to manufacture intermediate products.
- l Forecast is modelled in the DFUToSKUFcst table for INT1, INT2, and INT3 each of 4000 Qty on 1/1/2018.
- l AllocCal is specified in the SKUDemandParam table and SKUDemandParam:FcstAdjRule=3.
- l AllocCal is 25% each for four weeks, which makes it to 100% for all the four weeks.

Note : Prior to run the Generate Forecast Order process, you need to run the Generate Configure to Order process and the Level SKUs process.

In base BOM, FG1 is made of INT2. FG1@PL1 is parent and INT2@PL1 is subordinate, and BOM:DrawQty=1. The following are CTOCustOrder and CTOBOM:

