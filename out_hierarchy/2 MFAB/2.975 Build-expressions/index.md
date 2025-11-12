## 2.975 Build expressions

Using the Expression feature, you can run real-time calculations and build mathematical expressions on columns and projections, accessible through the tables and columns list. The built expressions can be stored and are available each time you view the SKU data.

For example, if you have various customer and forecast demands and you want to know the cost projections for some of its combinations, you can build an expression as shown below:

(X+Y)*Z

where X denotes a customer demand column (in Qty), Y denotes a forecast demand column (in Qty), and Z denotes the cost multiplying factor column.

1. From the SKU Projections Columns tab in the properties page, select the Expression column from the Selected Columns list and click Properties . The Expressions column page is displayed.
2. Specify the general properties.
3. Specify the type of operand in both of the Type drop-down lists of the Expression Criteria section. You can select either Column or Value .
4. l If you select Column , choose a column from the drop-down list.
5. l If you select Value , enter a numerical value.

To return to the Type drop-down list, click Reset .

4. Select an operator from the Operator drop-down list.
5. Click Apply to display the generated expression in the Expression section.
6. To modify the expression, click the operator of the generated expression. The operands are displayed in the Expression Criteria section. Make the changes and click Apply .
7. Click Done to save your changes.

8. Click Done in the Properties page to save the expression. The main page is displayed. The results can be viewed along with the SKU Projections.

You can also use existing expressions and build upon them to create a new expression:

1. Select Expression in one of the Type drop-down lists in the Expression:Column Properties page.
2. Select an operator from the Operator drop-down list.
3. Specify an operand in the other Type drop-down list.
4. Click Apply .

