## 2.1318 Actions

- l Searches: Use the drop down list to select a search to be used in the Replenishment Workbench. You can use to collapse and to expand the Search pane. Multiple searches are supported. See Apply multiple searches.
- l Scenarios: Allows you to work with scenarios. A Scenario drop-down option is displayed in the Search pane. You can click the drop-down list to select any scenario to use in the Workbench. The default is 'Live', which means no scenario is selected.

<!-- image -->

<!-- image -->

In the Live mode, any changes you make are applied to the main or primary tables in the database. Scenario mode allows you to perform what-if simulations by changing data in separate copies of tables within the database. These copies do not impact the live tables. If you exit the instance, the Scenario is set to the default.

There are two types of scenarios:

- o Public: A public scenario is displayed for all users of the workbench
- o Private : A private scenario is displayed only for the user who created the scenario.
- l Hierarchy Tree: Allows you to view aggregation or group by levels and SKU totals when at least
- one column is selected for Aggregation or Group By in the SKU Search properties in the List View. The first level node is highlighted as the default when you run a search. However, you can select All to view an aggregation of all SKUs in the Top pane thumbnail graph. Click any node to display

<!-- image -->

it in the Top pane thumbnail graph. You can use to collapse and to expand the Hierarchy pane. You can also click to maximize the hierarchy pane to occupy the entire left panel and click to restore the pane to the minimized position.

<!-- image -->

- l Dynamic Labels for Thumbnail Graphs: In Aggregation mode, the name of the selected aggregation column displays in the header bar of the Top pane. The column name for the next lower level of aggregation displays in the header bar of the Bottom pane. For example, if you are viewing data aggregated by Department and then SubDepartment, the Top pane displays 'Department' in the header bar and the Bottom pane displays 'SubDepartment' in the header bar.

Additionally, the name of the selected occurrence within the Top pane also displays next to the column name. For example, if the selected Department is 'Soup', then the Top pane header bar is displayed as Department:Soup.

The label for the each of the thumbnail graphs displayed in the Bottom pane displays the aggregation path for the level represented in that Bottom pane. For example, if you select Department, SubDepartment, and Location for aggregation and then selects a SubDepartment in the Aggregation Tree, the label displays the name of each Department, SubDepartment, and Location represented in each thumbnail graph.

When you select an occurrence within the Tree Control, the Thumbnail View displays the selected occurrence in the Top pane. The occurrences one level below that occurrence selected in the Tree Control are displayed as thumbnail graphs in the Bottom pane. If the selected occurrence from the Tree Control is the lowest level of aggregation, the thumbnails displayed in the Bottom pane are at the SKU level.

The Bottom pane of the Thumbnail View supports the number of thumbnails selected from the row/column picker. You can scroll up and scroll down to view thumbnails in the Bottom pane while the Top pane aggregated thumbnail remains fixed.

If the graph whose number of SKUs exceeds the MaxSKUAggregationCount defined in scpo\_ config.xml, the message "You have reached the maximum number of SKUs allowed for aggregation" is displayed.

- l Load Status message: Displays the load changes behavior in the following ways:
- o Loading Percent: Displays while data is loading in Non-Aggregation mode, which shows a running total as a percentage until complete. This field disappears once the load percentage reaches 100.
- o Loaded: Displays once the data load is complete in Non-Aggregation mode. The system displays the total number of components loaded when the load is completed.
- o Canceled Loaded: Displayed when you click Cancel Load in Non-Aggregation mode while data is still being loaded. The system displays the number of components that were loaded when Cancel Load was clicked.
- o Loading: Displays when the data is loading in the Aggregation mode.

- l Legend: Legends are displayed for the list of projections in the Thumbnail Graph View. Projections selected for the Thumbnail Graph View are defined in the Detail View (graph properties). Double-click any thumbnail graph or click the Display Detail View tab and select graph properties.

Note : Legends do not indicate the type of graph. They are parameters and are always displayed by their respective projection configuration color in a box.

