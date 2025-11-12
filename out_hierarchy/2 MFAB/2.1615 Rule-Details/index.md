## 2.1615 Rule Details

Models the defining criteria for the various rules. For each rule, ensure that you specify one or more criteria. Each criterion should consist of:

- l Table Name: The name of a valid table associated with a recommended shipment.
- l Table Column: The name of a valid column in the table specified in Table Name.
- l Relation: This field is displayed if the table selected in Table Name is one of those associated with the recommended shipment that can be interpreted from the destination or source perspective. For example: SKU can be interpreted from the source or the destination perspective, so you must specify in this field how the system must interpret the table.
- l Comparator: Comparison operator representing how the value in the Value field is interpreted (&gt;, &gt;=, =, &lt;, &lt;=, &lt;&gt;, or LIKE).
- l Value: The value that combined with the table name, column name, relation (if applicable), and comparator defines the criteria for the rule.

To create rule details, click Add , which is located to the far right of the Rule Details toolbar. The rule details are created and displayed in the Rule Details text box.

