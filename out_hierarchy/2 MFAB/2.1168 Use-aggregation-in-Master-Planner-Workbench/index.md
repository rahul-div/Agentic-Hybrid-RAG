## 2.1168 Use aggregation in Master Planner Workbench

In Workbench, the aggregation feature allows you to display SKU and resource information by groups of SKUs and resources (Collapsed view) as well as by individual SKUs and resources (Expanded view). Depending on how you set your properties on the Summary page, you can display resource information aggregated by resource column. On the Details page, you can display SKU information grouped by SKU columns or column SKUs depending on the SKU Display option you select on the Properties for Master Planner Workbench View: General tab. For the SKU columns view and Column SKUs view, the system allows you to set up a multi-level hierarchy based on columns (including user-defined columns) from the Item, Loc, and SKU tables. To set up aggregation, see Set up aggregation.

On the MP Workbench Details pages, you can view SKUs as either expanded or collapsed. After you expand a SKU, you can display individual SKUs in a SKU column grouping. By collapsing a SKU, you display only the group to which these SKUs belong, with their data aggregated accordingly. You can expand and collapse views in two different ways:

- l Use the Expand and Collapse icons
- o To expand an aggregated view so that all rows of data for the individual SKUs within a SKU column grouping are displayed, click Expand .
- o To collapse an expanded view so that all rows of data for the individual SKUs within a SKU column grouping are not displayed, so that only the individual SKU rows are displayed, click Collapse .
- o To specify the default view as Expanded or Collapsed, set the Default grid display option on the Properties for Master Planner Workbench Details: General tab.
- l Drill down and back in the hierarchy
- o To drill down to the next lower level in a hierarchy, click the hyperlinked column value of the SKU. You can continue down through as many levels as there are columns defined for aggregation. As you drill down, the other branches in the hierarchy are not displayed, but your path is reflected in a breadcrumb on the toolbar of the grid.
- o To return to any level of the hierarchy, click the corresponding hyperlinked value on the breadcrumb.

The same expand and collapse capabilities are available on the MP Workbench Summary page, except that, the data is displayed for Resources instead of SKUs.

You can set the default grid display to be either expanded or collapsed in the MP Workbench properties pages.

Note : Setting the expanded view as the default can slow the loading of data. If you are using the SKU columns view with multiple hierarchy levels, Expand always shows only the lowest level of the hierarchy, which is always the SKU. See Properties for Master Planner Workbench Details: General tab.

