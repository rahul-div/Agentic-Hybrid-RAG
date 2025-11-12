## 0.923 l Equation 1

StatSS:Qty (for any time bucket) = Safety Factor for that bucket x SQRT (DmdVar:DmdVar calculated for that time bucket)

DmdVar was calculated earlier (See Specify the parameters of the variance of demand over replenishment lead time).

Safety Factor for any bucket is calculated using the following equation:

- l Equation 2

Safety Factor = alphax (Eck)bera, xexpigamma x E(k)della, - E(K)

1

Unit Fill rate = (Order Fill rate specified in SkUSafetyStockParam: StatSS CSL, Order Factor

Note : If the calculated value of Safety Factor is negative, then it is set as zero and used in further calculation.

In Equation 2, E(K), which is also called the partial expectation of back orders, and alpha, beta, gamma, and delta (which are also called Keaton's coefficients) are calculated as follows:

E(K) for any bucket = Replenishment quantity for that bucket x (1 - SKUSafetyStockParam:StatSSCSL) / SQRT (DmdVar for that bucket)

The logic for calculating replenishment quantity that was described in Mean demand per unit time and replenishment quantity is stored in the AvgDmd table.

DmdVar was calculated earlier (see Specify the parameters of the variance of demand over replenishment lead time).

When you have determined the values of E(K) you can determine the appropriate values of alpha, beta, gamma, and delta by looking up in the following table:

| Values of E (K)      | alpha      | beta        | gamma       | delta      |
|----------------------|------------|-------------|-------------|------------|
| E (K) <= 0.0561025   | 1.94519891 | -0.06100591 | -2.70426890 | 0.50840810 |
| 0.1428794 >= E (K) > | 1.83513389 | -0.06567952 | -2.62970236 | 0.54505649 |
| 0.0561025            |            |             |             |            |
| E (K) > 0.1428794    | 1.82268153 | -0.06609373 | -2.65829265 | 0.56235517 |

When the appropriate values of alpha, beta, gamma, and delta have been determined, you can calculate the Safety Factor using Equation 2. When the Safety Factor has been calculated, statistical safety stock can be calculated using Equation 1.

