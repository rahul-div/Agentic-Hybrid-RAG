## 2.478 Default Infeasibilities Objective

If the option value is set to False, user defined infeasibilities can be specified in the objective levels, using filters.

Default:

True

Deliver Demand At Bucket Start

Demand dates that are not aligned with the bucket boundaries are mapped to a specific bucket. When the lpopt.demand.out output file is generated, if a demand is met on-time, the demand met date written to the file can be the demand due date or the bucket start date.

If the option value is True , the bucket start date is written as the date when the demand is met.

Default:

False

