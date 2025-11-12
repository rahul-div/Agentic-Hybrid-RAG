## 0.1092 Import resource loads

To constrain scheduled receipts, you must provide the load that can be placed on a particular resource. You can either import the resource load details (ImpResLoadDetail table) from an external system or have the Calculate Master Plan process generate the resource loads (ResLoadDetail table) for each individual supply order.

Enterprise Supply Planninguses the imported resource load detail rows as input, without changing or deleting them. For a SchedRcpts row that matches an imported ImpResLoadDetail row, Enterprise Supply Planning creates new ResLoadDetail rows for any Resources. It generates exceptions if the imported ResLoadDetails violate a constraint on the resource.

Enterprise Supply Planninggenerates ResLoadDetails for a scheduled receipt with no matching ResLoadDetail row if there is a valid SchedRcpt:ProductionMethod. If an ImpResLoadDetail row that was supposed to match this scheduled receipt was imported, it is not deleted. The resource projections for the affected Resources are displayed as per computed ResLoadDetails. Enterprise Supply Planning generates an exception.

Enterprise Supply Planningdoes not generate ResLoadDetails for a scheduled receipt with no matching ImpResLoadDetail row if there is no valid SchedRcpt:ProductionMethod. However, it uses the scheduled receipt as supply.

Enterprise Supply Planninguses resource load details only for scheduled receipts. The parameters that must be available in the ImpResLoadDetail table include:

- l The item causing the load on this resource: Item (This must be equal to SchedRcpts:Item).
- l The location of the resource: Loc (This must be equal to SchedRcpts:Loc).
- l The date on which the scheduled receipt defined in this row expires: ExpDate (This must be equal to SchedRcpts:ExpDate).
- l The date when production from this run is actually scheduled to be available as part of On Hand: SchedDate (This must be equal to SchedRcpts:SchedDate).
- l The start date associated with the resource load detail: StartDate (This must be equal to SchedRcpts:StartDate).
- l This value is populated during the import of resloaddetail to distinguish between multiple resloaddetail records that are for the same SKU and have the same SchedDate and StartDate combinations, but different quantities: SeqNum (This must be equal to SchedRcpts:SeqNum).

You typically import actual resource load detail data into the ImpResLoadDetail table as part of a batch process. See the Supply Chain Planning and Optimization Installation/Administration Guide .

