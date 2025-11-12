## 2.279 Planning Options

Select from the following options:

- l Buffer Lead Time : Select this option to use the buffer lead time specified in the SKUPlanningParam table.
- l Constrain Purchase Lead Time : Select this option to enforce the lead time defined for the raw material or the bill of material item at the highest level. If this option is selected, then Enterprise Supply Planning does not create a supply if the order date goes beyond the plan start date or OH post date, considering the defined lead time for the supply method from the arrival date or SchedDate for the SKU. Also, SKUException 6013 is thrown.

If the option is not selected, then supply is created with order date before the plan start date, OH post date or arrival date within the lead time from plan start date or OH post date. If both freeze duration and NoNewSupplyDate on the SKU are present, then supply considers the later date.

- l Shrinkage : Select this option to inflate demand quantities according to the shrinkage factor.
- l Retain Past Due Date : Select this option to consider past due demands on their actual need dates. If you choose to deselect it, then Enterprise Supply Planning considers past due demands on Plan Start Date.

