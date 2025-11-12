## 0.1252 Output

When the excess rule consumption is set to 1 for the non-storable subordinate, the parent SKUs ProdRequirement: NeedDate is considered in ascending order while consuming the excess subordinate into its parent. If more than one parent has ProdRequirement on the same day, the parent with higher SKUMatAllocParam:ParentPriority is chosen and the excess non-subordinate bulk is consumed into it. If parent ProdRequirement have same ProdRequirement: NeedDate and same

SKUMatAllocParam:ParentPriority, then the name of the item is considered in alphabetical order.

The parents with ParentPriority= 0 are not considered for excess consumption outside ExcessLookAheadDur. The ExcessLookAheadDur and ParentPriority gives the flexibility to prioritize parents while consuming the bulk. So, to consider parents with demands in near term and lower priority in the long term within ExcessLookAheadDur, set their ParentPriority =0.

The excess non-storable subordinate is consumed by parent SKUs in the following sequence:

1. Ignore the parent SKUs that do not have a record in SKUMatAllocParam for excess consumption.
2. Consider the ProdRequirements of all parent SKUs for excess consumption in ascending order of ProdRequirement:NeedDate till ExcessLookAheadDur.
3. Consider the ProdRequirements of all parent SKUs for excess consumption in ascending order of ProdRequirement:NeedDate outside ExcessLookAheadDur and PlanEnd date.
- a. Consider parent SKUs with non-zero SKUMAtAllocParam:ParentPriority for excess consumption outside ExcessLookAheadDur.
- b. Ignore the parent SKUs with SKUMAtAllocParam:ParentPriority=0 for excess consumption outside ExcessLookAheadDur.

PM Min 1500

ParentPriority 1

ParentPriority 2

BOM

1FG

4. If the non-storable subordinate remains, overload the parent production resource to consume the excess non-storable subordinate into its parents. In this scenario, the excess consumption sequence is as follows: 2FG 11D 12D 1130 140 150 160 170 180 190 200

200

200

• 200

- a. ProdRequirements within ExcessLookAheadDur.
- b. ProdRequirements outside ExcessLookAheadDur.
5. If the non-storable subordinate remains, consume it first into parent that has available resource capacity, and then into highest priority parent by overloading the resource.

Note : To consume the entire subordinate based on NeedDate, ExcessLookAheadDur for parents must be at least PlanDur.

