## 2.973 Use target and related SKUs

Target SKUs are the set of SKUs that result from your search (see Manage searches), or from selecting related SKUs and clicking Set target SKU s. You can use the Previous Page , Go to , and Next Page links at the top of a page to change the target SKUs that are displayed. The relationship of the related SKUs to the target SKU, and their links within the network, are determined by the system using the Sourcing and BOM tables. A level number code for each SKU is calculated depending on the relationship of SKU to the others. See Determine the level of each SKU.

In Plan Analysis, Target SKUs are displayed in the upper region of the Plan Analysis page with multiple related SKUs, displayed in the form of tabs, located in the lower region of the page. If tabs for related SKUs are selected for display in Plan Analysis Properties page for Plan Analysis View, only one grid for the target SKU is displayed, along with the related SKUs. If no tabs are selected for related SKUs, multiple grids for the target SKUs are displayed based on the properties set for the target SKU in the General tab of the Plan Analysis Properties page. This is true for both the grid and the graph views.

In Scorecard, the target SKUs are displayed in the upper region of the Scorecard page. Depending on the options set on the target SKU properties page, the Scorecard page can have one or multiple target SKU grids displayed.

Related SKUs comprise the following:

- l The source and subordinate SKUs that are connected to the target SKU through a BOM or Sourcing row. These have the next highest level number in their Sourcing and BOM relationships to the target SKU.
- l The destination and parent SKUs that are connected to the target SKU through a BOM or Sourcing row. These have the next lowest level number in their Sourcing and BOM relationships to the target SKU.
- l The ultimate sources and subordinate SKUs that can be connected to the target SKU through one or more levels of BOM and Sourcing rows. These have the highest level number in their Sourcing and BOM relationships to the target SKU.
- l Ultimate destination and parent SKUs that can be connected to the target SKU through one or more levels of BOM and Sourcing rows. These have the lowest level number in their Sourcing and BOM relationships to the target SKU.

The following diagram illustrates these relationships.

XO

DC1

X@

DC2

Plant

B1 @ Plant

YQ

DC1

YQ

<!-- image -->

If Y@ Plant is the target SKU, then the tabs return the following results:

- l Destinations and Parents: Y@DC1, Y@DC2
- l Ultimate Destinations and Parents: Y@DC1, Y@DC3
- l Sources and Subordinates: A1@ Plant, A2@Plant
- l Ultimate Sources and Subordinates: B1@Plant, B2@Plant, B3@Vendor

