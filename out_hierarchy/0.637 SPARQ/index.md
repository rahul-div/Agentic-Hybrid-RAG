## 0.637 SPARQ

If SKUPlanningParam.AltSourceRule is set to 1 then the proportional sourcing functionality is enabled using the Sourcing.Factor, ProductionMethod.Factor and PurchMethod.Factor in conjunction with the Sourcing.priority, ProductionMethod.priority and PurchMethod.priority column values.

The proportionality is considered only for the supply methods of the same priority. For example, if the total demand is 100 units (4 demands of 12, 8, 56, 24 units) and there are four supply methods SM1 (Prio 1, Factor 40), SM2 (Prio 1, Factor 60), SM3 (Prio 2, Factor 70), SM4 (Prio 2, Factor 30). Consider that SM1 and SM2 can satisfy only 20 units of demand while SM3 and SM4 can satisfy the remaining 80. Then, supply will be as follows:

SM1 - 8, SM2 - 12, SM3 - 56, SM4 - 24

The proportionality follows a round robin mode and every single demand is not split into the supplies from different supply methods. In the above example, if there was a single demand of 100 units, then it would be planned 20 units along SM2 (Higher Factor) and 80 units along SM3 (Higher Factor). Any subsequent demands will pick up SM1 or SM3, to ultimately achieve the required proportionality.

Note : The split factor is considered across all the effective ranges for all supply methods for the same SKU, if the supply methods have the same priority.

If AltSourceRule is set to 0 then the Sourcing.Factor, ProductionMethod.Factor and PurchMethod.Factor values are ignored and only priority value is used from the Sourcing, ProductionMethod and PurchMethod tables.

MPSRule set to coverage

