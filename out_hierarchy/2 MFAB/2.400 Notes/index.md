## 2.400 Notes :

- l The planning engine default values of the Cost consumed inv and Artif cost buffer options are True . You should set them to False . The application sets the values to False . Therefore, if you click Set Options , the options are displayed with the values set to False .
- l Under the Basic tab, from the LPOPT solver drop-down list, if you select MPA , the following options are added to the advanced options set automatically:
- o MPA Use Tight For Phase1 : The option value is set to 0.
- o Max Parallel Threads : The option value is set to 4.

If you select the Advanced tab and click Set Options , the previous options with the corresponding values are displayed. You can modify the values of the options.

- l Under the Basic tab, if you select the Enable Lotsize check box, the following list of options are set to the values mentioned, in the planning engine automatically:
- o Lotsize Method : The option value is set to sweep.
- o Lotsize TW Breakout : The option value is set to 1.
- o Lotsize Semi Constrained Sweep Up : The option value is set to 1.
- o Lotsize By Buffer : The option value is set to 1.
- o Lotsize Create All Infeas Cap Vars : The option value is set to TRUE.
- o Lotsize Direction : The option value is set to multiple.
- o Lotsize Opplans : The option value is set to all.
- o Lotsize Check : The option value is set to material capacity.

If you select the Advanced tab and click Set Options , the previous options except Lotsize Direction , Lotsize Opplans ,and Lotsize Check are displayed. The options that are not displayed are set to the default values in the planning engine and therefore are not displayed under Set Options . You can modify the values of these options.

Under the Basic tab, if you select Enable Lotsize and do not select Disable Reoptimization , the Lotsize Reopt option is added to the advanced options set automatically. The Lotsize Reopt option can only be set from the Basic tab and you cannot modify the value of this option from the Advanced tab. If you click Preview , the Lotsize Reopt option is displayed in the LP Options window.

If you select the Enable Lotsize and Disable Reoptimization check boxes, the Lotsize Reopt option is set to False which is the planning engine default value and therefore it is not displayed in the LP Options window.

- l Under the Basic tab, if you select the Prorate Coverage Duration check box, the network\_ days\_cover option is added to the advanced options set automatically. You cannot modify the value of this option from the Advanced tab. If you click Preview , the network\_days\_cover: 0 option is displayed.
- l Under the Basic tab, from the Exact Network drop down list, if you select Forward bucket or Forward and Backward bucket , the Exact Network option is added to the advanced options set automatically. If you select the Advanced tab and click Set Options , the Exact Network option, with the option value set as 4 (Forward bucket) or 5 (Forward and Backward bucket), is displayed. You can modify the value of the option. The option value set in the Advanced tab overrides the value selected from the Exact Network drop-down list under the Basic tab.
- l Under the Basic tab, from the Campaign Workflow drop-down list, if you select Big Bucket , the following options are added to the advanced options set automatically:
- o campaign\_big\_buckets : The option value is set to 1.
- o campaign\_weights\_eval\_buckets : The option value is read from the CampaignBucketWeight table.
- o campaign\_for\_buckets : The option value is set to the value entered in the Duration field under the Basic tab.

Note : In the LP Options window, the duration is displayed in days. The duration is converted into a corresponding number of LP buckets and set in the planning engine when the Generate Master Plan (LPOpt) process is run.

- o campaign\_frozen\_buckets : The option value is set to the value entered in the Freeze Duration field under the Basic tab.

Note : In the LP Options window, the frozen duration is displayed in days. The frozen duration is converted into a corresponding number of LP buckets and set in the planning engine when the Generate Master Plan (LPOpt) process is run.

Under the Basic tab, If you select the Respect Campaign Min Qty and Respect Priority Min Qty check boxes, the following options (with the option values set to 1) are added to the advanced options set automatically:

- o campaign\_run\_op\_min\_quantity\_ob
- o campaign\_include\_operation\_priority

You cannot modify the value of the options from the Advanced tab. Therefore, if you click Set Options , the options are not displayed in the grid. If you click Preview , the options are displayed in the LP Options window. You can modify the options only from the Basic tab.

The advanced LPOpt options are categorized as follows:

- l Lot Sizing options
- l Miscellaneous options
- l MPA-IPathFinder options
- l Numerical options
- l Performance options

