## 0.171 Populate the compound workspace page

To populate the page you must first apply a search as with any Flexible Editor page by selecting a search in the Search drop-down list. This search applies to the primary view in the top pane.

To populate the secondary views in the lower pane, click Cascade in the top pane. The secondary view displays rows from its specified Flexible Editor page that are related to the rows in the primary view. The relationship specified between the views when you created the compound workspace determines which records you see. For example, if the primary view is based on the BOM table and the secondary view is based on the SKU table, more than one relationship is possible. The page could be defined to use either of two different relationships between the two tables: (BOM.ITEM = SKU.ITEM and BOM.LOC=SKU.LOC) or (BOM.SUBORD= SKU.ITEM and BOM.LOC=SKU.LOC). Therefore, based on the relationship you chose, different records could appear.

Note : If you apply either dynamic or static column filters to the primary view that eliminate some rows, the rows that appear in the secondary view are still based on all the rows that met the original search criteria.

For more specific data, check one or more rows in the top pane before clicking Cascade . The derived view is populated with only those rows that relate to the selected rows.

If you use a time allocated view, the derived view populates with data that falls in the time horizon specified for time allocation. That is, it should have at least one quantity fall in the time allocation period.

