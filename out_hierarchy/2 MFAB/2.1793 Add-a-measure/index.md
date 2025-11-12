## 2.1793 Add a measure

1. In the User Defined Measures tab, click Add . The Measure Definition pane is displayed.
2. In the Name field, enter a name for the measure (for internal use).
3. In the Display Name field, enter a display name for the measure.
4. From the Application drop-down list, select the required application.
5. From the Base Table drop-down list, select the base table value DFU .

Note : User-defined measures can be created for both SKU and DFU based tables currently.

6. Select the orientation as Low values are good or High values are good from the Orientation drop-down list.

Note : The value selected here determines whether a KPI measure is positive or negative in the KPI gadget.

<!-- image -->

7. In the Data Precision field, enter the number of digits to be displayed after a decimal point (0-10) using the icon. Or you can directly enter the number of digits in this field using the keyboard.

Note : In case there is a conflict between the Data Precision field value set here and the Precision field in the User references page, the precision specified here overrides the precision set in the User Preferences page.

8. In the Description field, enter a description for the measure.
9. Select the Editable check box to make the measure data editable in the pages where the measure is accessed from, such as Demand Workbench and Demand Worksheet.
10. Select Future , Past , or Past &amp; Future to ensure that only the data from the future, past, or past &amp; future time period is editable.
11. Select the Multi Level check box to make the measure multi-level.
12. Select the Lookup in Time check box to display only the measure tables which have time dimension in the Storage Columns section and to display the time dimensions in Lookup Settings tab of the Data Input/Output Level section.

The Lookup in Time check box is enabled only when the Multi Level check box is selected and the selected Aggregation Type is Lookup/Lookup . The Extrapolated check box is disabled when Lookup in Time check box is selected.

Note : When the Lookup in Time check-box is selected, the time dimension is displayed along with all other dimensions of the Measure table. When it is not selected, the time dimension is not displayed while all other dimensions of the measure table are displayed.

13. From the Aggregation Type drop-down list, select the required aggregation type. For more details, refer to Supported aggregation types.

