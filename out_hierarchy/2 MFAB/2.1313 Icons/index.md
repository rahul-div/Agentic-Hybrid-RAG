## 2.1313 Icons

- l Pin: Determines the slide behavior for the Search Panel. You can collapse the Search panel by clicking Pin . The panel minimizes into a vertical tab which can be clicked to reopen. If the Search panel is unpinned and a new search is launched, the Search panel is automatically collapsed as soon as you click outside of the Search Panel. You can pin the Search panel back by clicking Unpin . By default, the Search panel is displayed in the pinned mode each time the instance is opened.

- l Instance Properties: Displays the Instance Properties dialog box where you can define the default view to be displayed for this instance. It also allows you to set the Start Rolling Date.
- o Default View: Allows you to select the default view from a drop down list.
- o Time Period Display: Select whether the calendar date selects the beginning or the end of the time period. Some information, such as safety stock, may have a different value during the first minute of the period than at the last minute of the period. The changes are updated immediately when you click OK . You need to click Reload, if you want to apply the same changes to the Thumbnail View. The property is saved to the instance if you click Save .
- n Beginning of Time Period: Displays peg data or base projection data from beginning of time period.
- n End of Time Period: Displays peg data or base projection data from end of the time period.
- o Hierarchy Display Mode: Allows you to select whether to Aggregate or Group SKUs by the columns selected in the List View.
- n Group By: Enables you to see groupings of SKUs based on selected columns in List View Properties. When you run a search, the system builds a hierarchy of the selected columns and groups the SKUs into each level of the hierarchy. The first level of the hierarchy is selected by default and the system displays all of the SKUs for that level of the hierarchy. If you select another level of the hierarchy, the system displays the SKUs that belong in that new level of the hierarchy.
- n Aggregation: Enables you to aggregate SKUs based on selected columns in List View properties. When you run a search, the system builds a hierarchy of the selected columns and aggregates the SKUs into each level of the hierarchy. The first level of the hierarchy is selected by default and the system aggregates and displays all of the SKUs for that level of the hierarchy. If you select another level of the hierarchy, the system aggregates and displays the SKUs that belong in that new level of the hierarchy.
- o Use Today For Start Date: Allows you to set the start date with the options given below.
- n Selected: The application immediately updates the Start Date with the current date. If data has already been loaded, the system will immediately reload the data using the current date. If this option remains selected upon Save All Properties for the instance, the application window opens with the current date at the next login.
- n Deselected: The application window opens with the last saved date at the next login
- o Click OK to save the changes. The application window will open with the selected option at the next login.

- l Slider control: Allows you to constrain the number of records to be retrieved from the selected search. The default maximum value is set by the Administrator in System Properties. If the result of the search exceeds the maximum value, a warning message is displayed in the header portion of the window.

Note : The default value defined in System Properties is 1000.

- l Load: Starts the process of loading the List View with the data from the selected Search.
- l SKU Search Properties: Displays the SKU and its Related Table columns Selection pop-up. This pop-up can be used to include or exclude columns and also to change the display sequence of the columns.
- o Available Properties: Displays the list of tables and columns available for selection. To select a table column, highlight and click add to add it to Selected Properties.
- o Selected Properties: The list of table column currently selected for display in the List View grid. You can select up to 150 table columns to be included in the List View grid.
- n Property Name: Displays the name of the column selected for display in the List View grid. Move the cursor over the Property Name to display a tooltip with selected table and column name.
- n Column Sort: Allows you to define the sorting of the data for each column. You can define the sorting on each column by clicking the Column Sort column for the selected projection.

The system changes the display to a button that can be toggled through the following options:

- l None: This column will not be used to sort the data.
- l Ascending: The search results are displayed in ascending order for the selected column.
- l Descending: The search results are displayed in descending order for the selected column.

In Aggregation mode, when you click a column heading in the List View, the sorting is applied only to the subset of SKUs aggregated to the selected node. When you click a different Aggregation node, the sorting returns to default sorting as defined in the SKU Properties.

If you define column sorting on the List View and then navigate to the Detail View, then that sorting is applied to SKUs in the Go To Control. Once you click a different Aggregation node within the Detail View, the sorting returns to default sorting as defined in the SKU Properties.

Note : SKUStatStatic columns are excluded from the sorting option. The sorting of search results based on SKUStatStatic is not supported.

SKUStatStatic columns are not available for Aggregation. If you select the Aggregation for any SKUStatStatic column, the system displays a warning message and removes the selection (s) before it return to the List View.

- n Display Name: Enable you to change the Display Name for any column.
- n Go To: Allows you to select the columns to be displayed in the Go To panel. When you select a column here that column is displays in the Go To panel in the Detail View. Item and Loc are default columns and cannot be deselected. You can select a maximum of 8 columns including Item and Loc. If you select more than eight columns, an error message is displayed.
- n Hierarchy: Allows you to select the columns to be used in the Hierarchy Tree. The Hierarchy Tree control Aggregates or Groups data based on the selection made in the Hierarchy Display mode in Instance Properties Group by or Aggregation is performed in the order in which the selected Aggregate columns are displayed.
- l Add: Adds a selected column to the Selected Properties list. You can add more columns by selecting one column at a time from the Available Properties.
- l Add All: Adds all columns to the Selected Properties list. You can select up to 150 columns to be displayed in the projection.
- l Remove: Removes a selected column from the Selected Properties list.
- l Remove All: Removes all columns from the Selected Properties list.
- l Move Up: Moves the selected column up in the display order. You can also click a column and drag it into position.
- l Move Down: Moves the selected column down in the display order. You can also click a column and drag it into position.
- l Related Pages: You can use the Related Pages link to navigate to any page related to a SKU. All FE instances and other SKU-related GUI instances defined in the metadata relation from the SKU table are displayed in the related navigation drop down menu. You can navigate to instances by clicking the appropriate instance. The metadata relation which defines this instance is displayed in the parenthesis. Select at least one SKU from the List View to navigate to the other related pages. You can select multiple SKUs by using the CTRL button on your keyboard, the selected rows is highlighted. Pin a target and Anchor a target are supported..

Note : You can also navigate to Replenishment Workbench instances from the current GUI instances and FE Instances based on the relations to the SKU Table, provided you have access to the Replenishment Workbench.

- l Save All Properties: Saves change made to Properties (including User Preferences and the Row Column Picker). Changes are saved with the instance and applied when the application window opens at the next login. You can Save the changes at any point during the open session. When you close the Replenishment Workbench without saving the changes, the following warning message is displayed - "Property changes have not been saved. Proceed with closing tab(s)?'
- o OK: Exits the application window without saving changes.
- o Cancel: Closes the warning message and remains in the application to allow you to save the changes before exiting again.

<!-- image -->

