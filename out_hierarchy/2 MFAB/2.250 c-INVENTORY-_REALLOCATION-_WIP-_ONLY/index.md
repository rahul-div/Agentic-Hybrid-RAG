## 2.250 c. INVENTORY\_REALLOCATION\_WIP\_ONLY :

- l Restricts inventory reallocation based on WIP and ignores inventory reallocation opportunities due to lot size excess
- l Improved performance at a small cost to optimality

5. NUMSLICES : When demands have same priority, they are sliced into equal parts and planned separately, so that all these demands share the supply equally. NUMSLICES is the number of slices that can be made for sharing the supply. It has performance impact and must be set effectively.
6. DEMAND\_INTEGER\_SLICING : When the demands have a same priority, they are sliced into equal parts (based on the value of NUMSLICES property) and planned separately, so that all the demands share the supply equally. Consider a demand of quantity 66 and numslices value 10, the sliced demand is 6.6. When this property is enabled, this rounds off the sliced value to the nearest integer, in this case sliced demand will be 7 instead of 6.6.
7. CALCULATEDEMANDPLANCOST : During planning, Agile-Workflows calculates pegging cost for each demand. This can degrade performance if the plan cost is not required in reporting. Set this flag to false to improve performance.
8. BASEPLAN\_CUMULATIVE\_RC : Root-cause in Agile-Workflows calculates the root-cause for each demand individually. This can lead to inaccuracies in the total root-cause generated, especially during inventory reallocation. The same inventory can be reallocated multiple times for different demands, underestimating the total shortage. When this flag is set to true, root-cause is executed in a cumulative manner across all the exception demands, which restricts the same inventory being utilized by multiple demands during the root-cause calculation. In this run, the lot-size constraint is not respected as the root-cause must be calculated for all demands. Demand using the excess remaining from the lot size is not considered with any root-cause making it invalid during the resize-more workflow.

BASEPLAN\_CUMULATIVE\_RC : Enables cumulative root-cause after base plan and also after each incremental planning. It does not affect the cumulative root-cause generation that occurs when there is an input from the application. For example, the input can be from the Demand Supply Workbench &gt; Display Constraints action. BASEPLAN\_CUMULATIVE\_RC should be set to true to plan the PLANNABLE constraint demands.

There are cases where even with ignoring lot size due to cascaded lateness, some demands may turn out to be PLANNABLE after the cumulative root-cause run. In order to generate root-cause for these demands, the run is re-executed only for these PLANNABLE demands in an individual mode with the root-cause quantity cached as a very small quantity. So, it is considered during the resize-more workflow, however it does not adversely affect the total shortage reported.

Note : Enabling this flag is recommended, if the total shortage for the material or resource is important than the shortage pegging to each demand. As in case of cascaded demand exceptions, the root-cause resolution for a demand includes root-causes for all other demands, which may not be set accurately.

9. NOCARRY\_CLEANUP\_LIMITED : The push planning feature ensures that the on-hand inventory is not stored and pushed to the next stage in the supply chain. If there is an on-hand quantity at a location and a SKU is defined as non-storable ( SKU:StorableSw is 0), the on-hand quantity is pushed to the next level SKU (downstream SKU) of the supply chain.

Following are the prerequisites for no-carry SKUs push planning:

- l Next level SKUs of a no-carry SKU must not have capacity constraints
- l Next level SKUs of a no-carry SKU must not have lot-size constraints
- l No-carry SKUs are not part of an assembly
- l No-carry SKUs must not have any excess at the end of imports
- l Stock orders are modeled on the no-carry SKUs

When the NOCARRY\_CLEANUP\_LIMITED flag is set to true, the solver computes as follows:

- a. Identifies and caches the no-carry SKUs that are considered during demand planning or during WIP capacity reduction.
- b. Runs the following clean-up strategies for each cached SKU:
- a. Excess on hand at end (EOHAE) clean-up : During planning, if there is an excess on-hand inventory at the no-carry SKU, the excess is pushed to the next level SKU by creating a dummy operation plan.
- b. Excess on hand (EOH) clean-up : After running the EOHAE cleanup strategy, for each cached SKU, identifies the locations where EOH is reported with a difference in Lot Produce Time and Lot Consume Time. The next level SKU operation plan for these lots is expedited to ensure that the Lot Produce Time is same as the Lot Consume Time. Thus, no EOH at the no-carry SKU.

Excess created on a no-carry SKU in the following scenarios are pushed to the next level SKU:

