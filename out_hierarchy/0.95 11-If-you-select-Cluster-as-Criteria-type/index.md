## 0.95 11. If you select Cluster as Criteria type :

- a. From the Table and Column drop-down lists, select the required values to perform a search. The criteria table list contains all the tables that have primary and secondary relationships with the primary table.
- b. From the Operator drop-down list, select the operator to use to compare the column's value to another value.
- c. In the Values field, click Find . The Cluster View dialog box is displayed.
- d. To define search criteria for a particular node of a cluster during run time, select the Prompted cluster entry field option.
- e. Select the Mandatory Criteria check box to make the column value as mandatory. * symbol appears beside the column name for the mandatory column on Search Prompt window.

Note : The Mandatory Criteria check box is applicable only if the Prompted cluster entry field is selected.

- f. Select a cluster and click Apply .

Note : You cannot select the cluster group for a search. Only one cluster can be selected. However, you can define multiple search criteria with cluster.

12. Click Apply to add the criteria to the list. Every criteria that you add is assigned an alphabet identifier and is added to the Equation field.
13. Create, edit, or delete criteria until the search is accurately defined:

- l To add additional criteria, repeat Steps 5-7.
- l To edit a criterion, select it from the drop-down list, then click Edit
- .

To delete a criterion, select it from the drop-down list, then click Delete .

- o All the criteria are listed in the Equation field with the default "&amp;" operator.
- o You can use the "|" (OR) and "&amp;" (AND) operators in the Equation field. You can also use parenthesis to create more complex searches. For example:
- n A &amp; B &amp; C &amp; D
- n (A &amp; B) | (C &amp; D)
- n A | (B &amp; C | D)
- n A &amp; ((B |C) &amp; D)
14. Click Preview or Hide to view or hide the SQL Expression , which displays the SQL query where clause.
15. Click Done .

