## 2.1339 Graph Properties:

- l Stock Graph: Specify the following information:
- o Select the Stock Graph from the available Overstock, Out of Stock, and Stock Low graphs
- o Graph Name and Short Name
- o Graph Type (pie or column)
- o Number of Ranges (minimum of one, maximum of four)
- o Value of Ranges (D=Days, H=Hours)
- o Duration for each range. Ranges represent the days or hours to use to include SKUs within that particular piece of the graph. The system displays the actual range represented by the value entered in this field.

For example, an entry of 5 in the first range when using Days includes all SKUs with the designated stock situation in the next 1-5 days. An entry of 12 in the second range includes all SKUs with the designated stock situation in the next 6-17 Days.

- l Forecast Accuracy Graph
- o Select the FcstPerfStatic:AbsPctTotError table.
- o Graph Name and Short Name
- o Graph Type (pie or column)
- o Start Date or Keyword Option (with optional Offset of Days, Hours and Minutes)
- o Lag
- o Number of Ranges (minimum of one, maximum of four). Ranges represent the percentage of the total to display in each particular piece of the graph, starting at 100. The system displays the actual percentage range represented by the value entered in each field.

For example, an entry of 10 in the first range designates that all DFUs with a forecast accuracy in the top 10% (90-100) are included in that range. An entry of 20 in the second range designates that all DFUs with a forecast accuracy in the next top 20% (70-89%) are included in that range.

Note : The data for the forecast accuracy graph is retrieved from the AbsPctTotError column in the Demand Table FcstPerfStatic.

- l Over Capacity Graph - This graph is built specifically for ResException 14300 - Maximum Storage Capacity Threshold Exceeded.
- o Graph Name and Short Name
- o Graph Type (pie or column)
- o Start Date or Keyword Option (with optional Offset of Days, Hours and Minutes)
- o Number of Ranges (minimum of one, maximum of four)
- o Value of Ranges (D=Days, H=Hours)
- o Duration for each range. Ranges represent the days or hours to use to include resources within that particular piece of the graph. The system displays the actual range represented by the value entered in this field.

For example, an entry of 5 in the first range when using Days includes all resources that are over capacity in the next 1-5 days. An entry of 12 in the second range includes all resources that are over capacity in the next 6-17 Days.

- l SKU-Related Graph: Specify the following information
- o List of SKU-related tables and columns. This list is filtered to show only the SKU columns that are Numeric and non-Data Domain.
- o Graph Name and Short Name
- o Graph Type (pie or column)
- o Group By Column used to summarize the data in the selected column. At least one Group By column must be selected, and a maximum of five is allowed.Click Properties to display a window identifying the table columns that can be selected to summarize the data. For example, if you are graphing the StockLow column, you can summarize the StockLow quantities by Buyer Class, Department, Planner or Region.
- o Move Up: Moves the selected graph name and column name up in the display order. You can drag a graph and column name into the appropriate position.
- o Move Down: Moves the selected graph name and column name down in the display order. You can also drag a graph or column name into the appropriate position.
- o Delete: Removes the highlighted graph from the Selected graphs lists.
- o Add: Adds a graph selected from Range Graph and SKU-Related Graph list to the Selected Graphs list
- l Display/Hide Graph Values: Allows you to display or hide the value of graph in this Graph pane.
- l Graph Display Options: Use the following options to dynamically change the way the graph is displayed:
- o Legend: Displays a legend for the corresponding graph.
- o Group: Allows you to specify the unit of measure for graphs and the Group By column for the SKU-related Quantity graphs.
- l Number of Graphs: Allows you to select the number of graphs to be displayed in the Graph pane.
- l Graph Limit: Displays a warning message when SKU count exceeds the limit.

