## 2.1317 Icons

- l Pin : Determines the slide behavior for the Search Panel. You can collapse the Search panel by clicking Pin. The panel minimizes into a vertical tab which can be clicked to reopen. If the Search panel is unpinned and a new search is launched, the Search panel is automatically collapsed as soon as you click outside of the Search Panel. You can pin the Search panel back by clicking Unpin. By default, the Search panel is displayed in the pinned mode each time the instance is opened.
- l Instance Properties : Displays the Instance Properties dialog box where you can define the default view to be displayed for this instance. It also allows you to set the Start Rolling Date.
- o Default View : Allows you to select the default view from a drop-down list.
- o Time Period Display : Select whether the calendar date selects the beginning or the end of the time period. Some information, such as safety stock, may have a different value during the first minute of the period than at the last minute of the period. The changes are updated immediately when you click OK. You need to click Reload, if you want to apply the same changes to the Thumbnail View. The property is saved to the instance if you click Save.
- n Beginning of Time Period : Displays peg data or base projection data from beginning of time period.
- n End of Time Period : Displays peg data or base projection data from end of the time period.
- l Hierarchy Display Mode : Allows you to select whether to Aggregate or Group SKUs by the columns selected in the List View.
- o Group By : Enables you to see groupings of SKUs based on selected columns in List View Properties. When you run a search, the system builds a hierarchy of the selected columns and groups the SKUs into each level of the hierarchy. The first level of the hierarchy is selected by default and the system displays all of the SKUs for that level of the hierarchy. If you select another level of the hierarchy, the system displays the SKUs that belong in that new level of the hierarchy.

- o Aggregation : Enables you to aggregate SKUs based on selected columns in List View properties. When you run a search, the system builds a hierarchy of the selected columns and aggregates the SKUs into each level of the hierarchy. The first level of the hierarchy is selected by default and the system aggregates and displays all of the SKUs for that level of the hierarchy. If you select another level of the hierarchy, the system aggregates and displays the SKUs that belong in that new level of the hierarchy.
- l Use Today For Start Date : Allows you to set the start date with options given below.
- o Selected : The application immediately updates the Start Date with the current date. If data has already been loaded, the system will immediately reload the data using the current date. If this option remains selected upon Save All Properties for the instance, the application window opens with the current date at the next login.
- o Deselected : The application window opens with the last saved date at the next login.

Click OK to save the changes. The application window will open with the selected option at the next login.

- l Slider control : Allows you to constrain the number of records to be retrieved from the selected search. The default maximum value is set by the Administrator in System Properties. If the result of the search exceeds the maximum value, a warning message is displayed in the header portion of the window.

Note : The default value defined in System Properties is 1000.

- l Load : Starts the process of loading the Graph View with the data from the selected Search.

Note : Once you click Load, the system initially loads the first two batches quickly and then loads the remaining records in batches of 100. The number of pages loaded initially will depend on the number of Thumbnail Graph specified by you in the Row Column picker. While loading the first two batch processes, if you change the row column picker setting in the middle of the loading process, the remaining initial batches is loaded with the new row column picker setting.

- l Reload : Reloads the Thumbnail Graph View with changes made. This includes changes made in the Start Date, Duration, or Calendar fields, as well as new projections added to the Thumbnail Graph View (through the Detail View).
- l Cancel Load : Cancels the process of loading the Graph View with the selected SKUs.
- l Row Column picker : Click the icon and highlight the number of rows and columns to determine the number of graphs that is displayed per page. This setting is saved with the instance when Save All Properties is clicked.

Note : The maximum number of rows and columns that can be displayed is 6 by 6.

- l Save All Properties : Saves change made to Properties (including User Preferences and the Row Column Picker). Changes are saved with the instance and applied when the application window opens at the next login. You can Save the changes at any point during the open session. When you close the Replenishment Workbench without saving the changes, the following warning message is displayed - "Property changes have not been saved. Proceed with closing tab(s)?'
- o OK : Exits the application window without saving changes.
- o Cancel : Closes the warning message and remains in the application to allow you to save the changes before exiting again.
- l Duration : Allows you to use different projection duration on the Thumbnail View than you do on the Detail View. Often, a shorter duration can be preferable on the Thumbnail View because of the smaller graph size and quicker response time. The Thumbnail View duration defaults from the Detail View duration for a newly created workbench instance, but it can then be overridden and saved with the instance. The Calendar and Start Date entries from the Detail View continue to apply to the Thumbnail View.

Additionally, the legend for the Thumbnail graphs has been moved to the bottom of the graph pane.

