## 2.24 Cumulative percentage approach for numeric data types

This approach applies only to attributes with the numeric data type. Here, the members of the population are sorted in descending order of the attribute value. Also, a cumulative percentage value is calculated for each member of the population by accumulating the member value with that of all the members preceding it in the sorted list. In the cumulative percentage approach graph, the X-axis represents the percentage of members sorted in descending order of the attribute value. The Y-axis represents the cumulative percentage of the value of the attribute. You can define simple rules to specify the range of the population to be placed within each attribute segment.

The range for each rule is specified by the minimum (lower bound) and maximum (upper bound) values. The maximum value of the first rule is equal to the minimum value of the subsequent rule. A straight line parallel to the X-axis representing the maximum value (upper bound) for each rule, demarcates the different segments. However, the graph does not show a line for the 100th percentile, which represents the maximum value for the last defined rule.

The total value of a cumulative based rule should be between 0 and 100.

If there are insufficient rules to cover the cumulative range of 100%, the application specifies a default rule that covers the remainder of the cumulative range. The default rule is removed when you add a rule with the same range as the application defined default rule. However, if a rule is removed from a set of rules that covers the cumulative range of 100%, the application automatically adjusts the ranges of values among the remaining rules.

