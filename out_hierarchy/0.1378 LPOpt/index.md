## 0.1378 LPOpt

The LPOpt solver performs production smoothing if the Meet Production smoothing bands for resource objective is defined as part of the objective set in the Define Optimization Goals process page.

If this objective is defined with the Qualifier field value as None , production smoothing is performed based on 36 - Band0 Positive Tolerance and 40 - Band0 Negative Tolerance (the most constraining band) values.

To enable step-by-step production smoothing:

1. In the Define Optimization Goals process page, when defining the Meet Production smoothing bands for resource objective as part of the objective set, in the Qualifier field select ProdSmooth Band . The ProdSmooth Band field is enabled.

Note : A high priority objective must have the 38 - Band2 Positive Tolerance (highest tolerance) band associated with it and objectives with subsequent priorities must have the subsequent lower bands associated with them.

2. In the ProdSmooth Band field, enter the band whose tolerance values are used to smooth a resource.

To perform production smoothing after the planned orders are generated, when you define the objective set, enter the Meet Production smoothing bands for resource objectives after the Independent Demand objectives. To ensure that unnecessary operation plans are not created to meet the Production Smoothing objectives, enter the Minimize operation plans in plan horizon objective before the Meet Production smoothing bands for resource objectives.

