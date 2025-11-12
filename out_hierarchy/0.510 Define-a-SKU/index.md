## 0.510 Define a SKU

An item at a location is defined as a SKU. Before you define SKUs, perform the following:

- l Define locations that are part of SKU definitions in the Loc table. For each location, create a row in this table and specify a value in the Loc:Loc column.
- l Define the item component of each SKU in the Item table. For each item, create a row in this table and specify a value in the Item:Item column.

For each SKU, for which a master plan must be generated, create a row in the SKU table and enter values in the SKU:Item and SKU:Loc column.

To edit the SKU table, use Flexible Editor. For more information, see Work with Flexible Editor pages. The data imported into the SKU table through a batch process can create a SKU. For more information, see the Supply Chain Planning and Optimization Installation/Administration Guide . You can also use the SKU Maintenance pages to create a SKU.

