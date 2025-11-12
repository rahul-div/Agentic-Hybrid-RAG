## 2.1321 Actions

- l Searches: Use the drop down list to select a search to be used in the Replenishment Workbench. You can use to collapse and to expand the Search pane. Multiple searches are supported. See Apply multiple searches.
- l Scenarios: Allows you to work with scenarios. A Scenario drop-down option is displayed in the Search pane. You can click the drop-down list to select any scenario to use in the Workbench. The default is 'Live', which means no scenario is selected.

<!-- image -->

<!-- image -->

In the Live mode, any changes you make are applied to the main or primary tables in the database. Scenario mode allows you to perform what-if simulations by changing data in separate copies of tables within the database. These copies do not impact the live tables. If you exit the instance, the Scenario is set to the default.

There are two types of scenarios:

- o Public: A public scenario is displayed for all users of the workbench
- o Private: A private scenario is displayed only for the user who created the scenario.

- l Hierarchy Tree: Allows you to view aggregation or group by levels and SKU totals when at least one column is selected for the Aggregation or Group By in the SKU Search properties in the List View.

The first level node is highlighted as the default when you run a search. However, you can select All to view an aggregation of all SKUs in the Top pane thumbnail graph. Click any node to display it in the Top pane thumbnail graph. You can use to collapse and to expand the Hierarchy pane. You can also click to maximize the hierarchy pane to occupy the entire left panel and click to restore the pane to the minimized position.

When you select a node within the Tree Control, the system displays that aggregation in the Detail Graph and Grid. The SKU Header information displays only when the Detail View is displayed at the SKU level.

If the graph whose number of SKUs exceeds the MaxSKUAggregationCount defined in scpo\_ config.xml, the message "You have reached the maximum number of SKUs allowed for aggregation" is displayed.

- l Go To: The Go To Control is displayed in the left panel on the Detail View. It supports both Aggregation and Non-Aggregation mode. You can use to collapse and to expand the Lane selection pane. You can also click to maximize the lane selection pane that covers the search panel and click to restore the pane to the minimized position. Use Previous / Next

<!-- image -->

button to scroll through the list of SKUs in the Go To Control.

- o Aggregation mode: When Aggregation is turned ON, the Go To displays the individual SKUs that belong to the aggregation node selected in the Aggregation Tree. The Go To Control displays the Item, Loc, and user selected columns for each SKU, and enables a filter option to retrieve a specific Item or Loc, and user selected columns. When you select a single SKU in the Go To Control, the Detail Graph and Grid displays information for that single SKU.
- o Non Aggregation mode: When Aggregation is turned OFF, the Go To displays all the SKUs in the selected search. You can click any SKU in the Go To Control to display that SKU in the Graph and Grid in the Detail View.

The Go To Control also allows you to use filter option to get the specific Item or Loc in the Go To list. On filtered list, click any SKU to display that SKU in Detail Graph and Grid. The Previous / Next button is restricted to work within that filtered SKU list. If you exceed the filtered Go To list, the Previous / Next button is deactivated. Click Aa in Item or Loc to use advanced filtering capabilities. Click icon to clear the filter. Moreover, if you click another node within the Aggregation Tree, the filtered list clears automatically.

<!-- image -->

- l Calendar: Displays the frequency options to use for displaying projection data. For example, if 'weeks' is selected, the system displays the data in weekly buckets. The selection saves with the instance if you click Save All Properties , otherwise it defaults to the last frequency saved to the database for the instance.

- l Start Date: Displays the current Start Date to use for projection data retrieval. You can enter any valid date or use the drop-down to select the date from the calendar. In Instance Properties, selecting the checkbox 'Use Today for Start Date' determines current date is always defaulted in the Start Date field. If deselected, the date defaults to the last date saved to the database for the instance. This selection saves with the instance if you click Save All Properties .
- l Duration: Displays the current duration value to use for projection data retrieval. For example, if 90D is entered, the system displays 90 days data. You can enter the values in any valid duration syntax or use the drop-down to enter the individual duration components.
- l Legend: Legends are displayed for the list of projections selected for the Graph Projections selected for the Detail View are defined in the graph properties.

Note : Legends do not indicate the type of graph. They are parameters and are always displayed by their respective projection configuration color in a box.

- l SKU Header Columns: Displays the selected Table Column values for the SKU at the header level. The display wraps up to the additional line if required.
- l Projection Graph: Displays the Projection data for the current SKU in a graphical view. Based on the graph properties, selected projection data is displayed.
- l Projection Data: Displays the actual Projection data. Based on the projections selected for display and the calendar options, the bucketed values of the Projections are displayed. If projection name or projection date is displayed as hyperlink, the hyperlink can be pegged further for more detailed information.
- l Pegging Data: This panel is displayed when you click the projection data or the projection name in the Projection Data grid. You can use this pegging panel to review details of SKU projection data components that make up the SKU projection quantity. For example, if a cell on the page displays a value for TotDmd, you can drill down to see the values of the quantities that contribute to the total. In Scenario mode, the pegging requirements are not changed. When pegging into a table loaded with the scenario, the scenario table data is displayed. If the table is not a scenario table, base table data is displayed.

Breadcrumbs start building once you peg into the Projection Data panel. Breadcrumbs are displayed below the title bar of the Pegging Panel. You can click each piece of the breadcrumb to display that particular Pegging Panel again. For example, peg into TotDmd, then Peg into AjdAllocTotFcst, then peg into AllocTotFcst. At this point, breadcrumb builds with TotDmd&gt;AdjAllocTotFcst&gt;AllocTotFcst in the title bar. You can click TotDmd to return to that Pegged Panel or click AdjAllocTotFcst to return to that Pegged Panel. The breadcrumbs display the full path forward and backward when you access a Pegging Panel using the breadcrumbs.

You can continue to peg into a projection from an open peg panel, replacing the current panel with the next Pegged Panel or go directly to a table by either pegging into the projection name or projection data for that projection name. The default order of columns in each table is alphabetical, but you can modify it using Peg Properties . The Peg properties are enabled for

primitive projections like PlanArriv, RecShip, and so on. For composite projection like TotDmd, TotSupply, the Peg properties are not enabled. The records included within the specified date range are based on a specified date field in the table. For example, the records included in PlanArriv table correspond to all records with a SchedArrivDate within the date range specified for the workbench. You can change the SKUs while the Pegging Panel is open using either Previous / Next or Go To Control and remain in the Pegging panel. If you have pegged further than the first level in the Pegging panel. When you change the SKU the Pegging panel returns to the first Pegged panel. For example, if you peg into TotDmd, then peg into AdjAllocTotFcst, then peg into AllocTotFcst and change the SKU, the Pegging panel returns to TotDmd Pegging panel for that new SKU. Similarly, if you click List View or Thumbnail Graph View while Pegging panel is open, and then return to the Detail View, the Pegging panel remains open to whatever projection was pegged into before leaving the Detail View. If you have pegged further than the first peg, then leave the Detail View and select another SKU on the List View or Thumbnail View, the Pegging panel returns to the first Pegged panel. Example, you have Pegged into TotDmd, then AdjAllocTotFcst, then AllocTotFcst, then TotFcst, then you clicked on Thumbnail Graph View and select another SKU. When you return to the Detail View, the Pegging panel returns to the TotDmd Pegging panel. If you open the SKU Projection Properties while the Pegging panel is open and remove the projection currently pegged, the Pegging panel is also closed when you close the SKU Projection Properties.

The Pegging Panel closes before the new data is loaded when you perform any of the following while the Pegging Panel is open:

- o Change the Calendar/StartDate/Duration.
- o Change the Calendar/StartDate/Duration, but the Load is not clicked and then change to a new SKU.
- o Change the 'Time Period Display' in the Instance Properties.
- o Click the Load button on the Detail View (regardless of whether date changes were made).
- o Run a Search (regardless of whether changes are made in the Search criteria).
- o Change the value of 'UseTodayAsStartDate' in the Instance Properties.

