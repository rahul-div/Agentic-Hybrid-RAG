## 0.92 Notes :

- l The Ignore Case check box is applicable only if the Prompted entry field is selected. This option may decrease performance, and should be used with caution.
- l Ignore Case check box is disabled, when you enable the disable\_search\_ignore\_case check box in system properties.
7. To perform Hierarchical or Column type searches on the table, select Criteria type .
8. If you select Column Filter as Criteria type :
- a. From the drop-down lists, select the Table and Column to perform a search. This criteria table list contains all the tables that have primary and secondary relationships with the primary table.

Tables that have a primary relationship with the primary table should have names in the format &lt;table\_name&gt;(default). However, this may not occur when the table names are translated. Tables that have a non-primary relationship should have names such as &lt;table\_ name&gt;(&lt;secondary\_relationship&gt;). For example, consider the primary and criterion tables as BOM and ITEM. The following relationships are defined on these tables:

BOM\_TO\_ITEM -&gt; BOM.ITEM = ITEM.ITEM (Primary Relation)

BOM\_SUBORD\_TO\_ITEM -&gt; BOM.SUBORD = ITEM.ITEM (Secondary Relation)

In the previous example, the table names for the criterion tables can be Item(Default) and Item(BOM\_SUBORD\_TO\_ITEM), respectively.

Multiple table relations between the search primary table and search criteria table cannot be defined. For example, you cannot define criteria to contain ITEM(Default) and ITEM (BOM\_SUBORD\_TO\_ITEM) for the search.

- b. From the Operator drop-down list, select the operator to use to compare the column's value to another value.
- c. Select the values in one of the following ways:
3. l In the Values field, enter the value to compare to the column values. Click Find to select from a list of all values that currently exist for this column . See Enter search criteria values.
4. l To display a field where you can specify one or more values, select the Prompted Entry Field option.

- l To display a list of all the values that you can select from, select the Prompted Entry List option. When you apply a search that contains prompted criteria, a window is displayed, in which you can enter or select the values to use.
- l Select the Mandatory Criteria check box to make the column value as mandatory. The Asterisk (*) symbol is displayed beside the column name in the Search Prompt window.

Note : The Mandatory Criteria check box is applicable only if the Prompted entry field or Prompted entry list option is selected.

- l Select the Logged in user option to display the results of the search for this user. This option is displayed when the data type for the column is USER\_NAME, TEXT, UPPER\_TEXT and OPTION\_TEXT. If the search is created with this option, the user name is dynamically replaced with the user name of the user who is performing the search.
- l In the Date keyword area, enter the date to compare to the column values. This option is displayed only if the column is of the type Date or Date and time.
- l Use one of the following:
- o Enter a value or select it from the Calendar.
- o Select a date entity from the drop-down list, and apply an Offset value to specify the exact time.
- l You can set an instance as a context in which you are working. If an instance has been set, the search considers the set instance value as an additional parameter to the search. It applies the instance parameter as additional filter input and subsequently displays the filtered data. The instance is applied only for the implemented application table columns.
9. If you select Hierarchy as Criteria type :

Note : The Hierarchy option allows you to search the data between two levels, that is Upper level and Lower level . The application perform the search based on these level inputs provided for a selected hierarchy. The data stored in the parent table should be in hierarchical and parent table primary key information should exists in the hierarchy level table columns.

- a. Select a hierarchy applicable for this table from the Hierarchy drop-down list. The data in a table is classified under various hierarchies, whose data is maintained in the master data (MD\_HIERARCHY) table.

- b. Select a parent hierarchy level from the Parent level drop-down list that displays all levels of the selected hierarchy.
2. l Parent : Define search criteria for a particular node of a hierarchy. Click Find to select from a list of all values for the selected parent level. For more information, Enter search criteria values.
3. l Prompted entry field : Define search criteria for a particular node of a hierarchy during run time.
4. l Select the Mandatory Criteria check box to make the column value as mandatory. * symbol appears beside the column name for the mandatory column on Search Prompt window.

Note : The Mandatory Criteria check box is applicable only if the Prompted entry field is selected.

- c. Select the upper and lower levels of the hierarchy from the Upper level and Lower level drop-down lists respectively.

