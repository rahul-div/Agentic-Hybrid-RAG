## 0.1302 SPARQ

This feature helps to handle the excess supply that remains in SKUs until the end of the planning horizon. In this strategy, new supplies are created downstream of the SKU whose SKU: StorableSw is 0 . The new supplies are created by supply methods (production or sourcing) whose PushPriority value (ProductionMethod: PushPriority or Sourcing: PushPriority ) is defined. If SKU:StorableSw is 0 for the downstream SKU, the excess supply is pushed to further downstream SKUs based on the ProductionMethod: PushPriority or Sourcing: PushPriority . If there are multiple paths whose Sourcing: PushPriority or ProductionMethod: PushPriority is same, the primary key column values of the ProductionMethod or Sourcing table are alphabetically sorted.

The solver pushes the excess supply along the first path in the sorted list. After pushing the supply for the entire plan horizon, if there is excess supply left, the solver selects other valid paths where PushPriority is defined and pushes the excess supply based on the defined priority. If SKU: StorableSw is 0 for a SKU but there are no paths that have ProductionMethod: PushPriority or Sourcing: PushPriority defined, when the EOHAE resolver is run, it does not push the excess supply to the downstream SKUs and violates the storage constraint.

The PushPriority value can be defined at a Plant and a DC and the below mentioned tables are supported to enable this functionality:

- l ProductionMethod:PushPriority
- l Sourcing:PushPriority
- l SKU:StorableSw

