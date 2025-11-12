## 0.1367 SPARQ

Processes where if an inventory lot (WIP or Excess) is allocated to later due date demand (higher priority), which can be satisfied using fresh supply, the inventory / WIP / Excess is reallocated to an earlier demand (lower priority) to meet the earlier demand on time.

100

Inventory Reallocation is done in a Hard-Pegged Mode to maintain the pegging data in sync even after Inventory Reallocation.

The hard-pegged plan is cached in SPARQ with the help of a structure called a lot. This structure maintains the link between the consuming demand or supply plan to the producing supply plan at each level of the supply chain. This structure is critical to how inventory reallocation is executed in SPARQ.

A lot contains the following information about the link.

- l Owner: SKU / Resource / Supply Plan
- l ProducerId: Producing Plan ID
- l Time: Produce Time of Supply Plan
- l Qty in Buffer / Resource Units
- l CumulativeQtyPer: Cumulative Qty Per from Most downstream to this Level
- l ParentLot: Lot ID of the downstream linked lot. This can be only one.
- l Upstream IDs: List of upstream lot IDs. These can be more than one due to assembly or alternate or different parts of the plan pegged to the same downstream lot.

