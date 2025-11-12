## 0.1382 LPOpt

When you define the objective set that is used by the Generate Master Plan (LPOpt) process, using the Define Optimization Goals page, include the Product Mix objective in the objective set. To specify that resource allocation based on the product mix parameters must take priority over demand satisfaction, place the objective before the Independent demand objectives.

- l If the Product Mix bucket violation objective is used, the minimum and maximum ratios are maintained in every LP bucket in the period between CalPattern: StartDate and CalPattern: EndDate.
- l If the Product Mix cumulative violation objective is used, the minimum and maximum ratios are maintained cumulatively across all LP buckets in the period CalPattern: StartDate and CalPattern: EndDate.

On the Generate Master Plan (LPOpt) process page, in the Product Mix Run field, select the Quantity or Resource option to specify if the resource allocation defined for a SKU group is in terms of production quantity or resource capacity.

