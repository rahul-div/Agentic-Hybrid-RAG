## 2.1616 Rule Order By Details

Models the sorting criteria for the various rules. For each rule, ensure that you specify one or more criteria in the Rule Order By Details pane. Each criterion must consist of:

- l Table Name: The name of a valid table associated with a recommended shipment.
- l Table Column: The name of a valid column in the table specified in Table Name.

- l Relation: This field is displayed if the table selected in Table Name is one of those associated with the recommended shipment that can be interpreted from the destination or source perspective. For example: SKU can be interpreted from the source or the destination perspective, so you must specify in this field how the system must interpret the table.
- l Group By Rule: The Group By Rule can be one of the following aggregation operators: Min, Max, or Sum.
- l Order By: Allows you to specify the type of sort, either Ascending or Descending by selecting the corresponding button.

After you have specified values for these fields, click Add , which is located to the far right of the Rule Order By Details toolbar. The rule orderby details are created and displayed in the Rule Order By Details text box.

