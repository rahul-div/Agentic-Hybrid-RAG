## 2.592 Selective Advanced Indicator

If the Selective Advanced Indicator functionality is enabled, before solving each LP objective, the CPX\_ PARAM\_ADVIND parameter is automatically set to either 0, 1, or 2 and LP Method is automatically set to Primal Simplex, Dual Simplex, Barrier, or Concurrent based on the characteristics of the LP problem with this objective. This functionality can help to reduce the run time of Generate Master Plan (LPOpt) process.

To enable this functionality, in the Advanced Tab of the Generate Master Plan (LPOpt) process page, set the enable\_sel\_advind option to 1 . If the option is set to 0 (default), the Selective Advanced Indicator functionality is disabled.

Following are the applicable values with their descriptions for the CPX\_PARAM\_ADVIND parameter:

|   Value | Description                                                      |
|---------|------------------------------------------------------------------|
|       0 | Do not use the advanced starting information                     |
|       1 | Use the advanced starting information without presolve (default) |
|       2 | Use the advanced starting information with presolve              |

Note : Selective Advanced Indicator functionality is not supported when LPOpt solver is set as MPA in the Generate Master Plan (LPOpt) page.

