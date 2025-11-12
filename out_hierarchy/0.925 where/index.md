## 0.925 where:

- l u = The average demand per order in units, calculated as follows:

- l z = Safety Factor calculated on the basis of the previous table
- l a = Average number of orders during replenishment lead time calculated as follows:

where SKU lead time is calculated as follows:

- l If there is a value populated in the SKUSafetyStockParam:PlanLeadTime field, SKU lead time = SKUSafetyStockParam:AvgLeadTime

If not, SKU lead time is read from SKUPlanningParam:PlanLeadTime (which is derived from the Network table for DRP SKUs or read from SKUPlanningParam:MfgLeadTime (for MPS SKUs))

Log Normal and Cycle Service (Case 5)

In Case 5, the demand follows a log normal distribution. The natural logarithm of the demand follows a normal distribution. For an appropriate customer service level, safety factor is calculated as:

If there is a valu

AvgDmd and MSE, when both are time-varying

StatSS:Qty = Za * DmdVar: DmdVar
# 

"LT

2

2

G Di

2

+ 1

= SKUSa

Safety Factor( Service Level = A, =

= Natural logarithm

If not,

"LT

• c2b = DmdVar:DmdVar

• Id

• #LT

<!-- formula-not-decoded -->

= Mean lead time. This value is det where:

- l = value from the Z table (for normal distributions) for the customer service level A
- l = Natural logarithm
- l
- l = Mean demand per unit time
- l = Mean lead time. This value is determined according to the following logic:
- o If there is a value populated in the SKUSafetyStockParam:AvgLeadTime column, = SKUSafetyStockParam:AvgLeadTime.
- o If not, is derived from the Network table (for DRP SKUs) or read from SKUPlanningParam:MfgLeadTime (for MPS SKUs).

As is observable from these calculations, the Safety Factor has the periodicity of the intersection of AvgDmd and MSE, when both are time-varying. StatSS:Qty, which is calculated as , also has the same periodicity.

Time-phased CSL values, defined via the CSLTemplate and CSLTemplateData tables, and specified through SKUSafetyStockParam:CSLTemplate, are supported for Log Normal and Cycle Service. If timephased CSL data is provided then the value of SKUSafetyStockParam:StatSSCSL is used for any period prior to the effectivity of the earliest CSLTemplateData row.

