## 0.1097 Example :

For a Production Method with 3 Steps [Step1 (1 Day) -&gt; Step2 (2 Days) -&gt; Step 3 (3 Days)], for Scheduled Receipt starting on 1/1 and ending on 1/10, the Step Starts &amp; Ends will be evaluated as:

- l Step3: Start 1/7; End 1/10

- l Step2: Start 1/5; End 1/7

- l Step1: Start 1/4; End 1/5

If the Plan Current is 1/6, then the Resource Loading will only be done for Resources on Step3 on 1/7.

If the Plan Current is 1/5, then the Resource Loading will only be done for Resources on Step2 on 1/5 and Step3 on 1/7.

