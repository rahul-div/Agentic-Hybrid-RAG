## 2.325 Define Optimization Goals process page

You can use the page to define an objective set that the LPOpt solver must consider when it generates a master plan.

To define an objective set, perform the following:

1. Click More Actions and select Add . The Add Option Set window is displayed.
2. Enter a name for the objective set in the Name field, select the Public scope check box for the objective set to be available for all users, and click Done .
3. Enter the objective information in the Define Objective Level section of the Define Optimization Goals process page and click Save . The objective is displayed in the List of Objectives section.
4. Define all objectives that must be a part of this objective set, in the Define Objective Level section.

5. After all intended objectives are included in the objective set, to edit an objective, select the objective in the List of Objectives section and click Edit . The selected objective's parameters are displayed in the Define Objective Level section and are available for editing. You can edit (in-line) the Priority and Enable field values in the List of Objectives section. After editing, click Save .

Note : Even a soft constraint can be effectively hard, if the associated objective has a high priority (low Priority field value).The result of each objective optimization is to cut-off part of the feasible region for subsequent objectives. For example, if there is a high priority objective to maintain a maximum safety stock of zero and minimize this being violated, it almost has the same effect of specifying no carry. If this objective is moved to a lower priority, the other high priority objectives can violate this objective. LPOpt solves a sequence of objective functions such that the value for an objective with priority k is not affected by the solution for an objective with priority k+1. LPOpt looks for a solution to objective k+1 in the space of alternate optimum solutions for objective k. LPOpt assumes that the various business rules (objectives) of importance to a client form a hierarchical planning framework. The objectives form a strict priority. When a particular business rule is applied, the previous business rules cannot be violated any further. In other words, the optimal solution for previous objectives cannot be changed. The priority (sequence) of objectives is quite important and certain sequences of objectives may not be valid.

6. To delete an objective from the objective set, select the objective in the List of Objectives section and click Delete .
7. To copy an objective, select the objective and click Copy . An objective row is added in the List of Objectives section with the copied values.
8. To preview the syntax of an objective, click Preview .
9. To save the objective set with a different name, click More Actions and select Save As .

