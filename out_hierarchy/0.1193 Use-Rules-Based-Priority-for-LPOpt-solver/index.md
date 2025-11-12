## 0.1193 Use Rules Based Priority for LPOpt solver

Use Rules Based Priority for LPOpt solver to create LP Layers consisting of demand orders prioritized based on user-defined rules and to assign these layers to demand objectives, as following:

1. Define a rule set in the Field descriptions. In the rule set, create the rules to prioritize customer orders and forecast orders

Note : Do not define rules to prioritize stock orders since it is not supported by LPOpt solver.

For each rule that you want to create, specify Rule Name , Priority , Fair Share , LP Fair Share Bands , and LP Layer Type . Later, the Generate Master Plan (LPOpt) process (to be run in step 4) generates an LP Layer for each rule, as following:

- l Priority : As per the value set in the Priority field, the layer priority is populated for the corresponding LP Layer.
- l Fair Share : When the Fair Share option is enabled, the fair sharing feature is enabled for the corresponding LP Layer.
- l LP Fair Share Bands : Allows you to specify the LP Fair Share Band values separated by hyphen for the corresponding LP Layer. For example, 25-50-100. The default value is 100.
- l LP Layer Type : Allows you to select an LP Layer type as MeetLateAllowed or MeetLateNotAllowed for the corresponding LP Layer. The default value is MeetLateAllowed.

- o MeetLateAllowed - Select to allow if there is a delay in delivery of the demand
- o MeetLateNotAllowed - Select to not allow if there is a delay in delivery of the demand.

For the specification of Rule Details and Rule Order By Details , see Field descriptions.

2. Run the Calculate Rules Based Priority process for the defined rule set.

The Calculate Rules Based Priority process populates PrioritySeqNum for customer orders in the CustOrder table and forecast orders in the FcstOrder table, based on the rule details and rule orderby details of each rule in the rule set.

3. Define an objective set in the Define Optimization Goals page and link it with the defined rule set as following:
- a. Select the rule set from the RuleSet drop-down option for an objective set. This rule set is applicable for all objectives in the objective set. The default value is blank.
3. If RuleSet is selected as blank, demand objectives have Layer filter. But when a valid rule set is selected, demand objectives have Rule filter in place of Layer filter.
- b. Select a rule for each demand objective from Rule drop-down which has a list of all the rules defined as part of the rule set that is selected for the objective set.

When a rule is selected for a demand objective, the LP Layer created by the Generate Master Plan (LPOpt) process (in step 4) for the rule is assigned to the demand objective.

4. Run the Generate Master Plan (LPOpt) process with the defined objective set.

The Generate Master Plan (LPOpt) process creates one LP Layer for each rule in the rule set assigned to the objective set, such that the demand orders meeting this rule belong to the newly created LP Layer with the name as &lt; RuleSet Name &gt;\_&lt; Rule Name &gt;. LP Layer is created by populating the LPLayer table with the Layer Name, Layer Type, Layer Priority, DmdPriorityStart and DmdPriorityEnd (based on the range of PrioritySeqNum values of the demand orders which meet the rule) and LPDmdBands table with fair share band values.

Note : If there is an existing LP Layer with the same rule name, then the process deletes the existing entries of that layer from the LPLayer and LPDmdBands tables and populates the new entries.

