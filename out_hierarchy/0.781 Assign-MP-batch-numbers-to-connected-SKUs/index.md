## 0.781 Assign MP batch numbers to connected SKUs

To run the planning process for all connected SKUs in a single solve and to run the connected SKU plan in as many nodes as possible to support multi-action, you can use the  Compute Connected Network process page process page and assign Master Planning batch numbers to the SKUs in the connected tree of SKUs. SKUs are grouped through the following tables:

- l BOM
- l Sourcing
- l ProductionYield
- l ProductionStep
- l AltBOM

- l AltProductionStep
- l StorageRequirement

The Compute Connected Network (CCN) process groups the connected SKUs into one group to form a single supply chain. One of the criteria to group the SKUs is the resources which different SKUs share. CCN process provides the flexibility to connect or separate the supply chains based on resource constraints. For example, user can separate SKUs into a different batch which share common soft or off constraint resources. This enables each batch of SKUs to process faster and hence improve the overall run time performance of planning process in Live as well as Simulation mode.

The following are the prerequisites to enable the CCN to connect or separate the SKUs based on resource constraints:

- l Set RegroupBatchSKUs property to 1 in SRE\_NODE\_CONFIG\_PROPS.
- l Set RespectResConstraint property to 1 in SRE\_NODE\_CONFIG\_PROPS.

