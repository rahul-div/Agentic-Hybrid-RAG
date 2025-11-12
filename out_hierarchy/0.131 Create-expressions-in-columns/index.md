## 0.131 Create expressions in columns

Expression columns allow you to display calculated data in the Flexible Editor page. Data in expression columns is not stored in the database, but can be exported. An expression can:

- l Compare column values
- l Compare a column to a value
- l Perform a functions, like determination of the MIN (minimum value) between two columns.

Use the following guidelines when you build expressions:

- l The data type for expression columns can be numeric, duration, or date. The data type is determined by the first term in the expression.
- l You cannot create expressions based on columns that you don't have permission to.
- l You cannot base an expression column on another expression column, but you can create an expression that includes three or more columns.
- l In horizontal format, the system evaluates an expression column only if it is a non-sorted column, and the columns in the expression are not sorted.
- l The expressions Abs, Min, and Max use only the data in a particular cell (row) and not those of the whole column. For example, the following expression is not valid:

(Max C1) - C1

You cannot take the Max value in the whole C1 column and subtract the value from that particular cell. These functions allow you to create an expression such as:

Max (C1, C2, C3) that will display the highest value from the three columns.

The Min function returns the opposite: Min (C1, C2, C3) returns the lowest value from the three columns.

For both Min and Max, the expression should include a series of values. If you enter an expression such as MAX (C1), with only one column in the MAX function, it would return the column value C1 for that data row. The MIN function behaves similarly.

- l You can enter a function only once, and only as the first term in the expression. For example, the following expression is invalid:
- l The available mathematical functions that you can use in expressions are listed in the Operators list.
- l When you create SQL statements, a SELECT statement that contains one or more FUNCTION expressions (such as DECODE, MAX, MIN) requires an extra set of parentheses around the encapsulated expression terms. For example:
- o ((a) + b) must be expressed as (((a) + b))
- o ((a) + b)/3 must be expressed as (((a) + b))/3
- o ((a+b) - (a/3))/3 must be expressed as (((a+b)-(a/3)))/3
- o c * ((a+b)/3) +7*((d+e)/2) must be expressed as

```
Max (C1, C2, C3) - Max (C4, C5, C6)
```

c*(((a+b)/3)) + 7*(((d+e)/2))

Note : The extra spaces are for clarity and are not required.

1. Click Add Column . The Tables and Columns list window is displayed.
2. Select the {expression} column and click Add .
3. Select {expression} in the selected columns list and click Column Properties . The Expression tab is displayed on the Column Properties window.
4. Define the parameters for the expression. You can enter a standard SQL expression directly into the Expression box or use the Available Columns and Operators lists to build the expression. The Available Columns list includes all date, numeric, and duration columns from both the primary table and all related tables.

If you enter the expression directly in the edit field, be sure to spell the column names exactly as they are listed in the Available Columns list and enclose them in quotes. Use parentheses and arithmetic operators if you want to calculate a sum.

Note : Duration columns cannot be used in an expression if time allocation is in effect for the page. When time allocation is set on a page, all expression columns that are defined as duration columns are removed from the page.

5. Click one of the following:
2. l Pre-Aggregation : The system applies the expression to the data in the column, then calculates the sum of quantity columns. For more details, see Aggregate data.
3. l Post-Aggregation : The system aggregates the raw data column and then applies the expression.
6. Click Verify to validate the logic of the expression.
7. Click Clear Expression to clear the expression.
8. Click Save .

Note : You can add multiple expression columns to a Flexible Editor page.

