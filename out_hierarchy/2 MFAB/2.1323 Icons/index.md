## 2.1323 Icons

- l Pin: Determines the slide behavior for the Search Panel. You can collapse the Search panel by clicking Pin . The panel minimizes into a vertical tab which can be clicked to reopen. If the Search panel is unpinned and a new search is launched, the Search panel is automatically collapsed as soon as you click outside of the Search Panel. You can pin the Search panel back by clicking Unpin . By default, the Search panel is displayed in the pinned mode each time the instance is opened.
- l Instance Properties: Displays the Instance Properties dialog box where you can define the default view to be displayed for this instance. It also allows you to set the Start Rolling Date.
- o Default View: Allows you to select the default view from a drop-down list.
- o Time Period Display: Select whether the calendar date selects the beginning or the end of the time period. Some information, such as safety stock, may have a different value during the first minute of the period than at the last minute of the period. The changes are updated immediately when you click OK. You need to click Reload, if you want to apply the same changes to the Thumbnail View. The property is saved to the instance if you click Save.
- n Beginning of Time Period: Displays peg data or base projection data from beginning of time period.
- n End of Time Period: Displays peg data or base projection data from end of the time period.
- o Hierarchy Display Mode: Allows you to select whether to Aggregate or Group SKUs by the columns selected in the List View.
- n Group By: Enables you to see groupings of SKUs based on selected columns in List View Properties. When you run a search, the system builds a hierarchy of the selected columns and groups the SKUs into each level of the hierarchy. The first level of the hierarchy is selected by default and the system displays all of the SKUs for that level of the hierarchy. If you select another level of the hierarchy, the system displays the SKUs that belong in that new level of the hierarchy.

When the width of a column is adjusted, the same column for the composite projection in the Peg panel is also adjusted. Similarly, when the width of the column of the composite projection in the Peg panel is adjusted, the SKU Projection data column is also adjusted. Width adjustment are done not done for the single date grid or peg into a table.

Pegging of SKU Projection data is not enabled is Aggregation mode. However, in the Aggregation mode, if you select a SKU for an aggregation node in the Go To panel in the Detail view, the pegging is enabled. When you switch to a new aggregation node the Peg panel is closed. If you click a new SKU in the new aggregation node, you must have to select to peg into the projection data again.

- n Aggregation: Enables you to aggregate SKUs based on selected columns in List View properties. When you run a search, the system builds a hierarchy of the selected columns and aggregates the SKUs into each level of the hierarchy. The first level of the hierarchy is selected by default and the system aggregates and displays all of the SKUs for that level of the hierarchy. If you select another level of the hierarchy, the system aggregates and displays the SKUs that belong in that new level of the hierarchy.
- o Use Today For Start Date: Allows you to set the start date:
- n Selected: The application immediately updates the Start Date with the current date. If data has already been loaded, the system will immediately reload the data using the current date. If this option remains selected upon Save All Properties for the instance, the application window opens with the current date at the next login.
- n Deselected: The application window opens with the last saved date at the next login.

Click OK to save the changes. The application window will open with the selected option at the next login.

- l Load: Starts the process of loading the Graph View with the data from the selected Search.
- l Slider control: Allows you to constrain the number of records to be retrieved from the selected search. The default maximum value is set by the Administrator in System Properties. If the result of the search exceeds the maximum value, a warning message is displayed in the header portion of the window.

Note : The default value defined in System Properties is 1000.

- l Previous: Navigates to the previous SKU in the search list.
- l Next: Navigates to the next SKU in the search list.
- l SKU Projection Properties: Allows you to select and specify the order in which projections are included in the Projection Grid. Displays the Projection Selection pop-up, which can be used to include or exclude projections and also to change the display sequence of the projections.
- o Display Name: Enable you to change the Display Name for any column.
- o Add: Adds a selected column to the Selected Properties list. You can add more columns by selecting one column at a time from the Available Properties.
- o Add All: Adds all columns to the Selected Properties list. You can select up to 50 columns to be displayed in the projection.
- o Remove: Removes a selected column from the Selected Properties list.
- o Remove All: Removes all columns from the Selected Properties list.

- o Expression Manager: Displays the Expression Manager dialog box where you can create, edit, copy, and delete an expression. The Expression Manager screen lists all the expressions currently being used in the instance. When you click OK in the Expression Manager, all expressions listed are added as a part of the list of columns in the SKU Projection Properties . In both the Aggregation mode and Non-Aggregation mode, if an expressions is being used in the Thumbnail View and you edit or delete the expression. You need to click the Reload to update the expression changes in the Thumbnail View. Till that time the Thumbnail View displays only old expressions and their values.

The Expressions you select in the SKU Projections properties are added to the Projection Grid. You can also change expression properties in the Graph Properties. You can include/exclude the expression column(s) in the Projection Graph and/or the Thumbnail Graph from the Graph properties.

Scenarios are supported for expressions. The Export SKU Projections works same for expressions as it does for normal projection columns. Pegging is not enabled for expressions.

If you make changes to any expression (edit, add, delete) and close the Replenishment Workbench without saving the changes, the following warning message is displayed "Expression Definition Changes Not Saved."

- o OK: Exits the application window without saving changes.
- o Cancel: Closes the warning message and remains in the application to allow you to save the changes before exiting again.
- o Name: Displays the name of each expression.
- o Description: Displays the description assigned to each expression.
- o Expression: Displays the calculation for each expression.
- o Add expression: Displays the Expression Editor dialog box where you can define the components of the expression.
- n Expression Name: Enter a unique name for the expression. Expression name cannot be blank. The valid values an expression component accept is Alphanumeric. It does not support special characters.
- n Description: Enter a description for the expression name.
- n Expression Components: Allows you to add or delete an expression component:
- l : Enables first row of expression component. It adds one row at a time. Click again if you want to add more expression components. If you enter an invalid value while adding an expression component, a validation message "A component may not be comprised of two numeric values This component

- must contain two valid operands" displays before the Component ID column.
- l : Deletes last row expression component. It deletes one row at a time. You can delete multiple expression components one at a time.
- n Component ID: Displays a system-generated Component ID for each component of the expression.
- n Left Operand Type: Select an operand type from the drop-down list.
- n Left Operand: Enter a valid value.
- n Operator: Select an operator from the drop-down list.
- n Right Operand Type: Select an operand type from the drop-down list.
- n Right Operand: Enter a valid value.
- n Resulting Expression: Displays the sum of an expression you have created. Click OK to save changes and return to the Expression Manager dialog box.
- o Edit expression: Allows you to make changes to the existing expression.
- o Delete expression: Deletes the selected expression.
- o Copy expression: Allows you to copy an existing expression to a new expression with a new name. Also, you can modify or delete the components of the copied expression.
- l Move Up: Moves the selected column up in the display order. You can also click a column and drag it into position.
- l Move Down: Moves the selected column down in the display order. You can also click a column and drag it into position.
- l Export SKU Projections: Allows you to export the data currently active in the Grid/Graph. This can be either an aggregation node or an individual SKU. Click the Export SKU Projections button to launch Excelsheet and import the data for the selected SKU or aggregation node. Header information for the SKU or aggregation node is exported into the first column (SKU number or aggregation node name).
- l Related Pages: You can use the Related Pages link to navigate to any page related to a SKU. All FE instances and other SKU-related GUI instances defined in the metadata relation from the SKU table are displayed in the related navigation drop down menu. You can navigate to instances by clicking the appropriate instance. The metadata relation which defines this instance is displayed in the parenthesis. Pin a target and Anchor a target are supported.

Note : You can also navigate to Replenishment Workbench instances from the current GUI instances and FE Instances based on the relations to the SKU Table, provided you have access to the Replenishment Workbench.

- l SKU Header Properties: Allows you to select and specify the order in which SKU and Related Table columns are displayed in the header section of the page. Displays the data and its Related Table columns Selection pop-up. This pop-up can be used to include or exclude columns and also

to change the display sequence of the columns.

- o Available Properties: Consists of all SKUs and Related Table columns that can be used for projection.

Note : The values of these SKU Header columns are formatted using the User Preferences settings before being displayed.

- o Selected Properties: Consists of all SKUs and Related Tables that are currently being displayed.
- n Property Name: Displays the name of the column selected for display in the List View grid. Move the cursor over the Property Name to display a tooltip with selected table and column name.
- n Display Name: Enable you to change the Display Name for any column.
- o Add: Adds a selected column to the Selected Properties list. You can add more columns by selecting one column at a time from the Available Properties.
- o Add All: Adds all columns to the Selected Properties list. You can select up to 150 columns to be displayed in the projection.
- o Remove: Removes a selected column from the Selected Properties list.
- o Remove All: Removes all columns from the Selected Properties list.
- o Move Up: Moves the selected column up in the display order. You can also click a column and drag it into position.
- o Move Down: Moves the selected column down in the display order. You can also click a column and drag it into position.
- o Save All Properties: Saves change made to Properties (including User Preferences and the Row Column Picker). Changes are saved with the instance and applied when the application window opens at the next login. You can Save the changes at any point during the open session. When you close the Replenishment Workbench without saving the changes, the following warning message is displayed - "Property changes have not been saved. Proceed with closing tab(s)?"
- o OK: Exits the application window without saving changes.
- o Cancel: Closes the warning message and remains in the application to allow you to save the changes before exiting again.
- o Peg Properties: Allows you to select and specify the order in which columns are displayed in the Pegging panel. You can also set the sorting order of the data being displayed. It is active when you peg into a Table. The title of the window shows the Table name for which the Properties are being maintained. For example, if you are in the VehicleLoadLine table, when you click the Peg Properties, this window shows 'VehicleLoadLine Peg Properties'. When you click OK the system immediately updates the Table data in the Pegging Panel

with the updated column information. The hourglass displays while the data is being loaded. Selected columns and column widths are saved with the instance when you click Save All Properties .

Note : Peg Properties is applicable at the Table level.

- o Available Properties: Displays the list of tables and columns available for selection. To select a table column, highlight and click add to add it to Selected Properties.
- o Selected Properties: The list of table column currently selected for display in the List View grid. You can select up to 150 table columns to be included in the List View grid.
- n Property Name: Displays the name of the column selected for display in the List View grid. Move the cursor over the Property Name to display a tooltip with selected table and column name.
- n Column Sort: Allows you to define the sorting of the data for each column. You can define the sorting on each column by clicking the Column Sort column for the selected projection.
- n Display Name: Enable you to change the Display Name for any column.

The system changes the display to a button that can be toggled through the following options:

- n None: This column is not used to sort the data.
- n Ascending: The search results are displayed in ascending order for the selected column.
- n Descending: The search results are displayed in descending order for the selected column.
- o Add: Adds a selected column to the Selected Properties list. You can add more columns by selecting one column at a time from the Available Properties.
- o Add All: Adds all columns to the Selected Properties list. You can select up to 150 columns to be displayed in the projection.
- o Remove: Removes a selected column from the Selected Properties list.
- o Remove All: Removes all columns from the Selected Properties list.
- o Move Up: Moves the selected column up in the display order. You can also click a column and drag it into position.
- o Move Down: Moves the selected column down in the display order. You can also click a column and drag it into position.

