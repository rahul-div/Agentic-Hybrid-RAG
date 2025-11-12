## 2.119 Define the inputs for instance support

1. In the InstanceMap table, define the instances based on which the inputs are segmented.
2. In the EnableOpt column of each table record, enter the identifier that specifies the instances to which the record belongs. A record can belong to multiple instances.

Note : The EnableOpt column is valid for the following tables:

- l SKU

- l BOM

- l AltBOM

- l PurchMethod

- l ProductionMethod

- l ProductionStep

- l AltProductionStep

- l Sourcing

- l SourcingRequirement

- l ProductionYield

- l Res

- l LPLayer

- l LPDmdBands

- l StorageRequirement

Note : In the Flexible Editor pages, the EnableOpt column values are displayed in a drop-down list of all &lt; ID &gt;-&lt; Name &gt; pairs that are defined in the InstanceMap table. For example, the Item1 at Plant SKU belongs to the ESP1 and ESP2 instances and the InstanceMap table is as follows:

RM1 at Plant

RM2 at Plant

RM3 at Plant

FG at DC

<!-- image -->

|   ID | Name    |
|------|---------|
|    0 | Default |
|    1 | ESP1    |
|    2 | ESP2    |
|    3 | ESP1    |
|    3 | ESP2    |

