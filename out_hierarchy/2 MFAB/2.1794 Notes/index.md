## 2.1794 Notes :

- l When Multi Level check box is enabled and Aggregation Type selected is Lookup/Lookup, the Lookup Settings tab is enabled in the Data Input/Output Level Section. The dimensions and hierarchies are populated based on the measure table selected.
- l If the Aggregation Type for a measure is Formula/Indirect and if a measure relationship is not defined, then the measure is displayed in red color in the User Defined Measures grid.
- l Measure Relationship must be defined immediately after creating a measure, when the Aggregation Type selected as Formula/Indirect .
- l While creating stored measures, Aggregation Type is populated based on the datatype of the value selected in the Measure Column of the Storage Columns pane.
14. Select the Dynamic DataPoint check box and select the Measure Table of dynamic datapoint type to display the dimensions related to dynamic datapoint measure table in the Storage Columns section.

The dimensions are displayed as check boxes. To add a dimension to the Base Table, select the check box against the required dimension.

The Dynamic DataPoint check box is enabled only when the Multi Level check box is selected, and the selected Aggregation Type is Lookup/Lookup .

15. Select the color from the color palette. This color will be displayed in the Dashboard for Graph gadget.
16. Select the Is Published as Delta check box to specify if the stored user edit values of the scenario are the actual values or the delta between live and scenario value.
17. Select the Active check box to make the measure active which implies that the measure can be used.
18. Select the Stored check box to create the measure through the existing application or userdefined tables. The Storage Columns and Data Input/Output Level panes are activated.
19. Select the Extrapolated check box to make the measure extrapolated.

Note : Extrapolation is not supported for the following aggregation types:

- l Summation/Proportional
- l Average/Proportional
- l Formula/Indirect

- l Summation/Relative
- l Summation/Delta
- l Range/Replication
- l SummationInTime/ProportionalInTime
20. Based on the application and base table selected, a list of tables is displayed in the Measure Table drop-down list. From the Measure Table drop-down list, select the required measure table.

Note : The tables with cardinality equal to 1 or 3 (one to many or many to many drop-down list. For more information on cardinality, see Platform Installation/Administration Guide .

The selected table must have the following key columns (DmdUnit, DmdGroup, Loc, StartDate, and Dur). The values for the Demand Unit, Demand Group, and Location fields are automatically displayed.

21. Select the start date and duration for the selected measure table.
22. From the Measure Column drop-down list, select the required measure column.

Note : The values in the measure column list are populated based on the value selected for the measure table.

23. From the Measure Column Type drop-down list, select the type of measure column. This field is displayed only if the Measure Column value is of decimal datatype.
24. In the Data Input/Output Level section, select the required stored levels and stored filters.

Note : You must not create user-defined measures using partial Data Input/Output levels.

25. Select the Stored Levels tab. From the Hierarchy name drop-down list, select the required hierarchy name. From the Hierarchy level drop-down list, select the required hierarchy level.

Note : The Stored Levels tab is not displayed if Multi Level check box is enabled.

26. Select the Stored Filters tab. Select the required attribute from the drop-down list to condition the data. Enter a value and click Add.
27. Select the Stored Searches tab. Select the required search from the search drop-down list. This field is optional and is enabled only if the Editable check box is disabled.

Note : Only public non-prompted searches are displayed in the search drop-down list.

- l Click Search , the Search Manager window is displayed. The list of searches related to the measure table in the selected Storage Columns is displayed. You can add, delete, copy, or rename a search in the Search Manager window.

