## 0.1564 With the Unconstrained Dependent Demand feature :

In unconstrained planning, 'Parent A' production is not delayed, as enough production capacity is available. The Manufacturer uses the negative Projected On-Hand to indicate a subordinate availability issue. This indication will be used to make sure that the steps are run to make the subordinate supply available on time.

In the following diagram, planner can see the dependent demands placed for 'Subordinate B' irrespective of material constraint on it. Parent supply is created on time even though the 'Subordinate B' is meeting late.

Enable the Unconstrained Dependent Demand feature

<!-- image -->

You need to set the value of BOM:ConstrainedSw to 0, to make the dependent demand unconstrained.

When BOM:ConstrainedSw is set to 1, dependent demand will be placed based on the supply availability for the subordinate and if the dependent demand cannot be met based on the parent need date, then the Calculate Master Plan process moves the parent demand to a later date and places the dependent demand accordingly to meet the parent demand.

When BOM:ConstrainedSw is set to 0, dependent demand will be placed based on parent plan order start date (and before parent plan order start date if BOM:Offset is defined) irrespective of supply availability for the BOM. Also, it does not constraint the parent plan order due to delay in supply availability of subordinate materials.

Note : When BOM:ConstrainedSw is set to 0 and if supply for the placed dependent demand is not available over the planning horizon, dependent demand is not planned, and independent demand is unm

A SKU exception (6083: Unconstrained dependent demand has shortage of material on need date) is generated, if BOM:ConstrainedSw is set to 0 for Item-Subord combination.

Capacity = 50

Day 1

Day 1

