## 2.447 Allow Inf Late Demand

The option value determines whether to accurately or approximately model infinite lateness. You can select one of the following option values:

- l True : Approximate modeling. Provides run-time benefits at the cost of accuracy in backlog representation.
- l False : Accurate modeling. Creates an intensive network structure and can cause run-time increase for the benefit of accurate backlog representation.

Note : You should set the Allow Inf Late Demand option to False when using the Minimize lateness for demand fairshare for layer - by bucket, then band objective. This might result in memory load and run-time increase.

