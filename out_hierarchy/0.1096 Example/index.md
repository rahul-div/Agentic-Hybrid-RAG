## 0.1096 Example :

For a Production Method with 3 Steps [Step1 (1 Day) -&gt; Step2 (2 Days) -&gt; Step 3 (3 Days)], for Scheduled Receipt starting on 1/1 and ending on 1/5, the Step Starts &amp; Ends will be evaluated as:

- l Step3: Start 1/2; End 1/5
- l Step2: Start 1/1; End 1/2 (Capped by Start Date of the Scheduled Receipt)
- l Step1: Start 1/1; End 1/1 (Capped by Start Date of the Scheduled Receipt)

If the Start Date of the WIP is before plan current, then the Resource Loadings will be started for all the steps that are starting after the plan current.

