## 0.257 Notes :

- l You can only copy SKUs to existing locations; new locations cannot be created.
- l This feature is only used by the following SCPO applications: Fulfillment and Enterprise Supply Planning.
- l To use Copy SKU, you must have run permission for the feature and create/rename/update/delete (CRUD) permission for the Item and SKU tables. If not, a warning message is generated, when you navigate to the Copy SKU page. In addition, you must have permissions for other tables for any insert or update operations.

When you copy an item, all related SKUs for that item are copied to one or more existing locations. The following example illustrate this behavior:

Consider the items, locations, and SKUs in the following table.

| Items   | Locations   | SKUs   |
|---------|-------------|--------|
| A       | W           | A@X    |
| B       | X           | A@Y    |
| C       | Y           | B@X    |
|         | Z           | B@Y    |
|         |             | B@Z    |
|         |             | C@W    |
|         |             | C@X    |
|         |             | C@Z    |

Item B is to be copied. The source locations are X, Y, and Z since these are the locations that can be identified by the SKUs defined for B. The new item to be created is D. It can be copied to one or more of these locations only. If you specify the destination locations as X and Y for the new item D, the new SKUs created are D@X and D@Y, which are a copy of B@X and B@Y respectively.

| Items   | Locations   | SKUs   |
|---------|-------------|--------|
| A       | W           | A@X    |
| B       | X           | A@Y    |
| C       | Y           | B@X    |
| D       | Z           | B@Y    |
|         |             | B@Z    |
|         |             | C@W    |
|         |             | C@X    |
|         |             | C@Z    |
|         |             | D@X    |
|         |             | D@Y    |

While copying an item or SKU, the following tables are updated (if the table is used by the application):

- l Item
- l SKU
- l SKUDemandParam
- l SKUDeploymentParam
- l SKUDisplay
- l SKUPerishableParam
- l SKUPlanningParam
- l SKUSafetyStockParam

In addition, while copying an item you can select to copy details such as production and purchase methods, sourcing relationships, substitution rules and levels, supersession records, DFU-to-SKU relationships, and dynamic deployment sources. The following tables are updated depending on the selection (if the table is used by the application):

- l BOM
- l CPPFamily
- l DFUToSKU
- l DynDepSrc
- l ProductionMethod
- l ProductionStep
- l PurchMethod
- l Sourcing
- l SourcingRequirement
- l SubstRule
- l Supersession

While copying a single SKU, you can copy it to one or more locations. You can specify one or more destination items and locations. For example, assume there is a SKU A@X. While copying, if you specify the destination items as B and C, and the destination locations as Y and Z, then A@X is copied to B@Y, B@Z, C@Y, and C@Z where Y and Z are existing locations.

1. Click Copy SKU from the directory. The Add products by copying existing SKUs and items is displayed.
2. Specify if you want to copy an item or SKU.
3. Specify the source and destination items and locations.

4. Optionally, specify if you want to include production, sourcing, substitution, purchase method, supersession, DFU-to-SKU, and dynamic deployment source details.

Note : These options are available only while copying an item, not a SKU

5. Specify the effective and discontinue dates during which the copied records are active.
6. Click Save . The Copy SKU Summary page is displayed.

