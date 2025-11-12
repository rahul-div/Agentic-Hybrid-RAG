## 0.886 Example:

The finished good is prepared by using the raw materials 1 and 2. The raw material 1 can be prepared by using one of the two Production Methods, PM 1 or PM 2, and the raw material 2 can be prepared by using PM 3 or PM 4. For each BOM, the SKU.OHPost is compared with Eff and Disc to ensure the connections are valid. BOM.DrawQty and ProductionMethod.SplitFactor are used to prepare the raw materials.

Various cases with valid and invalid conditions for Production Method and BOM are discussed as follows:

BOM

Finished good @Plant

(Rule=4)

BOM1

(DQ=10)

(SplitFactor of

PM1 / SplitFactor

PM1

BOM 3

[(10/40) *10+(10/40) *20+(30/40) *10] *100

BOM 2

(DQ=20)

(DQ=10)

(Split Factor of PM1

/ SplitFactor of PM1

PM 2

(Split Factor of

PM2/SplitFactor

PM 3

Historical data of

finished

PM 4

Case 1: ProductionMethod and BOM valid

BOM 1

<!-- image -->

BOM 1

[(10/40)*10+ (10/40)*20+ (30/40)*10]*100

In this case, on comparing the SKU.OHPost date with the Eff and Disc of the BOM and ProductionMethod tables, it is found that all the connections are valid. Raw material 1 is calculated as follows:

<!-- image -->

BOM1

(DQ=10)

(SplitFactor of

PM1

PM 2

(Split Factor of

PM 3

Historical data of

finished

PM 4

PM1 / SplitFactor

Case 2: ProductionMethod valid and BOM invalid

BOM 1

<!-- image -->

1(10/40) *10+ (30/40) *10] *100

Here, SKU.OHPost lies outside the BOM.Eff and BOM.Disc range. Hence, BOM 2 is invalid. Raw material 1 is calculated as follows:

<!-- image -->

BOM 1

BOM 2

(DQ=20)

[(10/40) *10+(30/40) *10] *100-

BOM 3

(DQ=10)

[(30/30) *10] *100-

BOM1

(DQ=10)

*

(Split Factor of

PM1

PM 2

PM 3

PM 4

BOM 3

Historical

(DQ=10)

data of finished

good

Case 3: ProductionMethod invalid and BOM valid

* DrawQty of

BOM 1

<!-- image -->

Here, SKU.OHPost lies outside the ProductionMethod.Eff and ProductionMethod.Disc range. Hence, PM 1 is invalid. Raw material 1 is calculated as follows:

<!-- image -->

Note : For rules 4 and 6, the WMAPEMetrics:WMAPENodeSW allows the solver to consider the value 1 during WMAPE calculation, instead of 0. This way, the MAPE value is calculated at the intermediate node instead of the individual nodes.

