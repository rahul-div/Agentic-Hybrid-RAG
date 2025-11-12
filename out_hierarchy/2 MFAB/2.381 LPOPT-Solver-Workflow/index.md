## 2.381 LPOPT Solver Workflow

Select one of the following:

- l LPOPT Only : The LPOpt solver generates a master plan based on the options selected in the Generate Master Plan (LPOpt) process page and the objectives set in the Define Optimization Goals page.
- l LPOPT Map Clean Up : This option is enabled in the following cases:
- o From the Exact Network drop-down list, Forward Bucket or Forward &amp; Backward Bucket is selected and the Enable Lotsize check box is deselected. In this case, LPOpt generates a plan by modeling the network as an exact network and ignoring the lot size constraints. If the LPOPT Map Clean Up workflow is selected, in this plan, the infeasibilities caused by not respecting the lot size constraints are resolved

Note : This is the default workflow.

- o From the Exact Network drop-down list, Non Exact Network is selected and the Enable Lotsize check box is deselected. In this case, LPOpt generates a plan by modeling the network as a non-exact network and ignoring the lot size constraints. If the LPOPT Map Clean Up workflow is selected, in this plan, the infeasibilities caused by not respecting the lot size constraints and by the lead time approximations are resolved.
- o From the Exact Network drop-down list, Non Exact Network is selected and the Enable Lotsize check box is selected. In this case, LPOpt generates a plan by modeling the network as a non-exact network and considering the lot size constraints. If the LPOPT Map Clean Up workflow is selected, in this plan, the infeasibilities caused by lead time approximations are resolved.

Note : If the network is modeled as an exact network and if the Enable Lotsize check box is selected, the LPOPT Map Clean Up option is disabled.

