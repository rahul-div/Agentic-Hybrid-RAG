## 0.123 Add conditional formatting to number columns

Conditional formatting allows you to format number columns based on the conditions (rules) applied to these columns.

- vi. From the Text color drop-down list, select a color for the text.
- vii. Click Add .

Note : If you want to apply conditional formatting to multiple columns, repeat the steps for each column.

Application of these conditions on the numerical value in a column can change the background color of the column or text. This is done in the order in which the rules are written. Implies, the last rule takes precedence over the first. The rules are applied after all Data Aggregation, Time Allocation and Expression are calculated.

If for a column:

- l You apply &gt; 5 as orange and then &gt; 4 as red, in that order, then all values greater than 4 appear red, since it is the last rule in the list and hence overrides the &gt; 5 rule.
- l You apply &gt; 4 as red and then &gt; 5 as orange, in that order, then values greater than 4 and less than 5 appear red and values greater than 5 appear orange.
- l You apply &lt; 5 as orange and then set &lt; 4 as red, in that order, then all values between 4 and 5 appear orange and values less than 4 appear red.
- l You apply &lt; 3 as red and then apply &lt; 4 as orange, in that order, then all values less than 4 appear orange.

