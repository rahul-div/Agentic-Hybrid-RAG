## 0.922 Model distribution of demand over replenishment lead time

The mathematical model used to generate safety stock (in addition to the customer service criteria described in Establish customer service criteria) requires that you specify the type of empirical distribution that best fits the demand over replenishment lead time for this SKU. You specify this type in SKUSafetyStockParam:DmdDistType. The three types of distribution currently supported are as follows:

- l Normal: (DmdDistrType = 1)

- l Poisson: (DmdDistrType = 2)

- l Lognormal: (DmdDistrType = 3)

Generate statistical safety stock using the appropriate mathematical model

When the following elements have been calculated or specified, the algorithm has the necessary inputs to invoke the appropriate mathematical model to calculate statistical safety stock:

Variance of demand over replenishment lead time

Approximation of replenishment quantities

Type of customer service metric and service level

The type of distribution of demand over replenishment lead time

The details of the calculation or specification of each of these elements is discussed in previous sections.

The logic for the calculation of the statistical safety stock quantity depends on the type of distribution used to model demand over replenishment lead time (SKUSafetyStockParam:DmdDistType) as well as the type of customer service metric specified for the SKU (SKUSafetyStockParam:CSLMetric).

Following are the possible combinations of probability distribution and customer service metric.

| Probability Distribution Type                              | Customer Service Metric                                       | Supported in this release?   |
|------------------------------------------------------------|---------------------------------------------------------------|------------------------------|
| (SKUSafetyStockParam:DmdDistType) Normal (DmdDistType = 1) | (SKUSafetyStockParam:CSLMetric) Cycle Service (CSLMetric = 1) | Yes                          |
| Normal (DmdDistType = 1)                                   | Unit Fill (CSLMetric = 2)                                     | Yes                          |
| Normal (DmdDistType = 1)                                   | Order Fill (CSLMetric = 3)                                    | Yes                          |
| Poisson (DmdDistType = 2)                                  | Cycle Service (CSLMetric = 1)                                 | No                           |
| Poisson (DmdDistType = 2)                                  | Unit Fill (CSLMetric = 2)                                     | No                           |
| Poisson (DmdDistType = 2)                                  | Order Fill (CSLMetric = 3)                                    | Yes                          |
|                                                            | Cycle Service (CSLMetric = 1)                                 | Yes                          |
| Log Normal (DmdDistType = 3) Log Normal (DmdDistType = 3)  | Unit Fill (CSLMetric = 2)                                     | No                           |
| Log Normal (DmdDistType = 3)                               | Order Fill (CSLMetric = 3)                                    | No                           |

The specific steps employed for each of the five supported combinations of these two parameters are described in the following cases.

Normal and Cycle Service (Case 1)

In Case 1, statistical safety stock is determined using the following equation:

StatSS:Qty (for any time bucket) = Safety Factor x SQRT (DmdVar:DmdVar calculated for that time bucket)

DmdVar was calculated earlier (see Estimate the variance of demand in replenishment lead time).

Safety Factor is calculated by reviewing the z tables for a standard normal distribution for the service level defined in SKUSafetyStockParam:StatSSCSL. For example, if the service level is defined as 95% for this SKU, the corresponding z value from a standard z table is 1.645. Therefore, the Safety Factor in this case is 1.645.

Time-phased CSL values, defined via the CSLTemplate and CSLTemplateData tables, and specified through SKUSafetyStockParam:CSLTemplate, are supported for Log Normal and Cycle Service. If timephased CSL data is provided then the value of SKUSafetyStockParam:StatSSCSL is used for any period prior to the effectivity of the earliest CSLTemplateData row.

Normal and Unit Fill (Case 2)

In Case 2, statistical safety stock is determined using the following equation:

