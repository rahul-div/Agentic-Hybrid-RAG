## 2.595 Rules for requirement planning

The Calculate Requirement Plan process tries to generate an output based on the following considerations:

- l Demand priorities are not respected.
- l All lead times are respected.
- l All calendars respected in Master Planning are respected.
- l All production step relationships are respected.
- l The freeze durations defined for the SKUs and the No New Start Date values mentioned on the supply methods are respected.
- l OHPost is respected.
- l The lot sizes mentioned on all the supply methods are respected.
- l All requirements are created using the supply method of the SKU that has the highest priority and is effective on the need date.
- l Resources are considered as soft constraints by default.
- l All SKUs are planned as lot for lot or MPSRule 3 by default.

All demands for perishable SKUs on a single day are aggregated and processed as a single demand.

In Calculate Requirement Plan, the propagation of requirements is not governed by the meet late or meet early parameters. However, if the demands cannot be planned on the need date, then the Calculate Requirement Plan process carries the demands over to the next day and tries to plan the cumulative demand quantity for the SKU. This process of carrying over to create a supply continues till the plan end date. In case of no constraints, the requirements are created just in time.

The requirement creation for a parent is not linked to that of its upstream SKUs. Thus, even if the requirement for an upstream SKU is not created, the requirements for its parent are retained.

