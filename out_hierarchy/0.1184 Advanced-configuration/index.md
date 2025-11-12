## 0.1184 Advanced configuration

For information about these settings, see the Supply Chain Planning and Optimization Installation/Administration Guide .

- l Node configuration: Select the predefined node-specific settings that are required to run this process. The settings control time-outs for various actions and minimum and maximum number of nodes for your application.
- l Trace level : Select the level of tracing that should be logged by the node during the process.
- l Process Debug
- l Process Status
- l Application Exception
- l Save options history: Select this check box to save options that are currently set, so they can be used for future process runs.

Calculate independent demand sequence using rule based optimization Enterprise Supply Planning allows you to set specific rules within a rule set, to prioritize independent demands. Orders are then supplied by their priority sequence order.

Note : Ensure that you run the Calculate Sigmoid Priority process before you run the Calculate Rules Based Priority process. For related information, see Calculate independent demand priority using sigmoid.

1. Open the Calculate Master Plan process page from the directory.
2. Click Actions &gt; Add to create a unique rule set. The Add New Option Set page is displayed.
3. Specify the rule set name in the Option Set Name field. Select the Public Scope check box if you want all users to see this rule option set.
4. Click Done . The Calculate Rules Based Priority process page is displayed.
5. To populate the rule set with one or more rules:
- a. For each rule that you want to create, specify the Rule Name , Priority , and Logical Operator .

Note : Enterprise Supply Planning does not use the Priority field. However, ensure that you populate this field with some number. The Priority field is mandatory to create a rule.

- b. Click Add . The rule is created and displayed in the Rules field.
- c. To change the execution order of a rule within a rule set, select the rule whose relative position you want to change, and click Move Up or Move Down . Enterprise Supply Planning runs the rules based on the sequence of the rules displayed in the Rules field.
- d. For each rule, ensure that you specify one or more criterion in the Rule Details pane. Each criterion should consist of Table Name , Table Column , Comparator , and Value .
- e. Click Add . The rule details are created and displayed in the Rule Details field. Repeat steps a-e to create multiple rule criteria.
- f. For each rule, ensure that you specify one or more criterion in the Rule Orderby Details pane. Each criterion should consist of Table Name , Table Column , and OrderBy (Descending or Ascending). Click Add . The rule orderby details are created and displayed in the Rule Orderby Details field.
- g. Repeat step f to create multiple rule criteria.

For example, if XYZCORP is a top priority customer, you may want to create a rule where XYZCORP should always be prioritized before other customers. In this case, your rule details should be created as follows:

- l

- Table Name: CUST

- l

- Table Column: CUST

- l Comparator: =

- l

- Value: XYZCORP

To further prioritize XYZCORP orders based on maximum revenue and then the earliest ship date, your rule orderby details should be created as follows:

- l Rule orderby details 1
- l Table Name: CUSTORDER
- l Table Column: REVENUE
- l Comparator: = DESCENDING
- l Rule orderby details 2
- l Table Name: CUSTORDER
- l Table Column:SHIPDATE
- l Comparator: = ASCENDING
6. Click Actions &gt; Run . The process generates sequence numbers for independent demand and updates the PrioritySeqNum column in each of the demand order tables: FcstOrder, StockOrder, and CustOrder.

Note : If you do not define a valid ruleset, the Calculate Master Plan process uses the CalPriority as a default rule.

